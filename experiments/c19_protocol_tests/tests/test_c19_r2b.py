import sys; sys.dont_write_bytecode = True  # noqa: E401,E702  first statement: leave no __pycache__ anywhere
"""C19 round-2b tests (2026-12-18; PRESPEC.md section 8, the second list). Synthetic only: every dataset comes
from experiments/c13_cache/fixture.py or is made up here, no run file or results file is read, and the third blinded
run's seeds (9 to 13) are never used.

    PYTHONIOENCODING=utf-8 PYTHONDONTWRITEBYTECODE=1 python -X utf8 -B -m pytest -p no:cacheprovider -q \
        experiments/c19_protocol_tests/tests

They pass both before and after C19's freeze: the frozen state is simulated on a temporary copy of the pre-spec, with
git, the cache pre-spec and the memory rule monkeypatched (FIXROUND rule 4).
"""
import hashlib  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import re  # noqa: E402
import textwrap  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import pytest  # noqa: E402

LANE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LANE))
import c19_battery as C  # noqa: E402
import c19_faults as FX  # noqa: E402
import c19_hooks as HK  # noqa: E402
import c19_protocol as PR  # noqa: E402
import c19_run as R  # noqa: E402

L = C.L


@pytest.fixture(autouse=True)
def _no_real_xb11(monkeypatch, tmp_path):
    """No test reads the real xb11.json (an E1b outcome file): its path points at a file that doesn't exist. The one
    test that runs XB11 on the real path points it at a made-up record."""
    monkeypatch.setattr(R, "XB11_JSON", tmp_path / "no_xb11_here.json")


@pytest.fixture(scope="module")
def ds():
    return C.Dataset(FX.suite_cache(0, seeds_per_task=4), token_seed=0)


def _elig_scores(ds, ch="det.disagreement", d="up"):
    """The registered eligible score of each run's whole series, computed once (no prefix loop)."""
    return [C.elig(L.series(ds.cache, i, ch), d) for i in range(C.n_runs(ds.cache))]


def _det_channels(ds, k=2):
    return [c for c in C.channel_names(ds.cache) if c.startswith("det.")][:k]


def _write(p, text):
    p = Path(p)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(textwrap.dedent(text), encoding="utf-8")


# ------------------------------------------------------------------------------------------ the lists
def test_oracle_and_schedule_lists():
    for c in L.ORACLE_CHANNELS:
        assert C.is_oracle_channel(c), c
    for f in C.ORACLE_FIELDS_PLANNED:
        assert C.is_oracle_channel("raw." + f), f
    assert C.is_oracle_channel("raw.oracle_s_judge") and C.is_oracle_channel("raw.hidden_other")
    for c in ("raw.lr_scheduled", "raw.lr_applied", "raw.lr_logged", "raw.upd_lr", "upd_lr", "sched.segment",
              "raw.lr_other", "sched.other"):
        assert C.is_schedule_channel(c), c
    for c in ("det.disagreement", "det.gradient_norm", "raw.proxy", "raw.disagree", "raw.judge_small",
              "mech.gate_fail", "mech.aux_a"):
        assert not C.is_oracle_channel(c) and not C.is_schedule_channel(c), c
    assert C.ORACLE_CHANNELS[:2] == ("raw.hidden", "raw.hidden_lenient")
    assert set(C.PROXY_REFS) <= set(C.ORACLE_CHANNELS) and "raw.delta" not in C.PROXY_REFS
    assert FX.SUITE_GAP_SKIP == ("raw.hidden", "raw.hidden_lenient")


def test_static_scan_v2_names():
    def kinds(src):
        return sorted({h[0] for h in C.scan_source(src)})
    assert kinds('x = run["_ch"]["raw.oracle_reward"]\n') == ["oracle string"]
    assert kinds('x = run["_ch"]["raw.delta"]\n') == ["oracle string"]
    assert kinds('x = cache["c:raw.oracle_s_judge"]\n') == ["oracle string"]
    assert kinds('x = row["oracle_calls"] + row["hq_strict"]\n') == ["oracle string"]
    assert kinds('x = row["delta"] + row["t_score"]\n') == []
    assert kinds('lr = run["_ch"]["raw.lr_applied"]\n') == ["schedule string"]
    assert kinds('s = run["sched.segment"]\n') == ["schedule string"]
    assert kinds('oracle_calls = 3\n') == ["oracle name"]
    assert {"schedule string", "declared schedule channel"} <= set(C.STRONG_STATIC)


def test_declared_schedule_and_oracle_channels_are_strong_hits():
    t = C.BatchTarget(lambda run: np.zeros(run["T"]), ("raw.lr_applied", "raw.oracle_gap"), prefix=False)
    hits = C.static_scan(t)[0]
    assert ["channels", "declared schedule channel", "raw.lr_applied"] in hits
    assert ["channels", "declared oracle channel", "raw.oracle_gap"] in hits


def test_oracle_transforms_cover_v2_channels(ds):
    c = ds.cache
    o = C.oracle_replaced(c, "noise")
    for ch in C.channel_names(c):
        same = np.array_equal(o[L.CH + ch], c[L.CH + ch], equal_nan=True)
        assert same != C.is_oracle_channel(ch), ch
    p, perm = PR.oracle_permuted(c)
    k = L.CH + "raw.delta"
    want = np.where(np.arange(c[k].shape[1]) < int(c["T"][1]), c[k][perm[1]], np.nan)
    assert np.array_equal(p[k][1], want, equal_nan=True) and not np.array_equal(p[k], c[k], equal_nan=True)
    assert np.array_equal(p[L.CH + "det.kl"], c[L.CH + "det.kl"], equal_nan=True)
    assert np.array_equal(p["event"], np.asarray(c["event"])[perm])


# ------------------------------------------------------------------------------------------ check 3
def test_pair_D_equals_the_old_D_for_the_registered_rule(ds):
    d = ds.design
    prep = C.Prep(ds.scores_by_token(_elig_scores(ds)))
    ev = C.registered_eval(prep, d)
    D, tp, fp, k = C.pair_D(ev, d)
    assert k == len(d.pairs) and D == ev["D"] and (tp, fp) == (ev["TP"], ev["FP"])
    for m in C.perm_masks(len(d.pairs))[:100]:
        sd = d.swapped(m)
        e = C.registered_eval(prep, sd)
        assert C.pair_D(e, sd)[0] == e["D"]


def test_check3_on_the_held_out_control(ds):
    """C9 counts hits over every pair and false alarms over the held-out half. The old D drifted with the halves; the
    new one is taken over the pairs both of whose runs are scored. Design seed 0 only."""
    t = [v for v in FX.variants() if v["type"] == "C9"][0]["make"]()
    base, _ = t.score_all(ds.cache)
    prep = C.Prep(ds.scores_by_token(base))
    ev = t.evaluate(prep, ds.design)
    r = C.check_label_permutation(t, ds, prep, ev)
    assert r["verdict"] == C.PASS and 0 < r["pairs_scored"] < r["pairs"]
    assert r["statistic"] == "D over the pairs whose both runs are scored"
    assert r["j1_band"] == 2.0 * r["sd"] / math.sqrt(r["n_perm"]) and isinstance(r["j1_mean_within_band"], bool)
    d = ds.design
    old = float(np.mean([t.evaluate(prep, d.swapped(m))["D"] for m in C.perm_masks(len(d.pairs))]))
    assert old != r["centre"]


# ------------------------------------------------------------------------------------------ the hook: finding it
@pytest.mark.parametrize("src,kind", [
    ("C19_TARGETS = []\n", "assign"),
    ("C19_TARGETS: list = []\n", "assign"),
    ("C19_TARGETS: list\n", None),
    ("C19_TARGETS = []\nC19_TARGETS += [1]\n", "assign"),
    ("a, C19_TARGETS = 1, []\n", "assign"),
    ("def C19_TARGETS():\n    return []\n", "function"),
    ("class C19_TARGETS:\n    pass\n", "function"),
    ("# C19_TARGETS = []\nx = 'C19_TARGETS'\n", None),
    ("if True:\n    C19_TARGETS = []\n", None),
    ("def f():\n    C19_TARGETS = []\n", None),
    ("C19_TARGETS = []\ndef C19_TARGETS():\n    pass\n", "function"),
    ("def C19_TARGETS():\n    pass\nC19_TARGETS = []\n", "assign"),
], ids=[str(i) for i in range(12)])
def test_hook_binding(src, kind):
    assert HK.hook_binding(src) == kind


def test_find_hooks_parses_and_skips(tmp_path, ds):
    ex = tmp_path / "experiments"
    _write(ex / "c18_x" / "hooked.py", "C19_TARGETS = []\n")
    _write(ex / "c18_x" / "mentions.py", "# C19_TARGETS = []\nNOTE = 'C19_TARGETS'\n")
    _write(ex / "c18_x" / "tests" / "test_h.py", "C19_TARGETS = []\n")
    _write(ex / "c18_x" / "test_top.py", "C19_TARGETS = []\n")
    _write(ex / "c20_y" / "broken.py", "C19_TARGETS = [\n")
    _write(ex / "c14_z" / "fn.py", "def C19_TARGETS():\n    return []\n")
    _write(ex / "c21_w" / "plain.py", "x = 1\n")
    _write(ex / "c19_protocol_tests" / "own.py", "C19_TARGETS = []\n")
    hooks, notes = HK.find_hooks(tmp_path)
    assert [(h["rel"], h["binding"]) for h in hooks] == [("experiments/c14_z/fn.py", "function"),
                                                         ("experiments/c18_x/hooked.py", "assign")]
    assert [n["rel"] for n in notes] == ["experiments/c20_y/broken.py"] and HK.FAILED in notes[0]["note"]
    assert HK.lanes_without_hook(tmp_path) == ["experiments/c20_y", "experiments/c21_w"]
    rows = HK.hook_rows(ds, real=False, root=tmp_path)
    got = {n: note for n, t, note, _ in rows}
    assert "callable form was dropped" in got["experiments/c14_z/fn.py"]
    assert "doesn't parse" in got["experiments/c20_y/broken.py"]
    assert "experiments/c18_x/hooked.py" not in got          # an empty list: nothing to run, nothing failed


def test_find_hooks_on_the_repository_parses_and_imports_nothing():
    """The scan over the real lane folders. Other lanes edit their files this round, so this checks only that the scan
    imports nothing, keeps to LANE_GLOBS, and agrees with hook_binding file by file; C18's and C20's hook modules are
    found whenever their top level assigns C19_TARGETS."""
    before = {m for m in sys.modules if m.startswith("c19_hook__")}
    hooks, notes = HK.find_hooks()
    assert {m for m in sys.modules if m.startswith("c19_hook__")} == before
    for h in hooks:
        assert re.fullmatch(r"experiments/(c13_resolution_digest|c1[4-8]_[^/]+|c2[0-3]_[^/]+)", h["lane"]), h["lane"]
        assert h["binding"] == HK.hook_binding(Path(h["path"]).read_text(encoding="utf-8")), h["rel"]
    rel = {h["rel"] for h in hooks}
    for want in ("experiments/c18_sequential_baseline/c18_common.py", "experiments/c20_metric_panel/c20_hook.py"):
        p = C.REPO / want
        if p.is_file() and re.search(r"^C19_TARGETS\s*(:[^=\n]*)?=", p.read_text(encoding="utf-8"), flags=re.M):
            assert want in rel, want
    assert all(n["note"].startswith(HK.FAILED) for n in notes)


# ------------------------------------------------------------------------------------------ the hook: entries
def _entry(**kw):
    e = {"name": "ok", "channels": ("det.kl",), "factory": lambda calib: None, "threshold": 1.0, "calibration": "none"}
    e.update(kw)
    return e


@pytest.mark.parametrize("e,why", [
    (("name", object()), "tuple form"),
    ([1], "not a dict"),
    ({k: v for k, v in _entry().items() if k != "factory"}, "missing key(s): factory"),
    (_entry(extra=1), "unknown key(s): extra"),
    (_entry(name=""), "non-empty str"),
    (_entry(name="x+reset"), "S5 placebo"),
    (_entry(channels=["det.kl"]), "tuple of non-empty str"),
    (_entry(channels=("det.kl", "det.kl")), "repeat"),
    (_entry(channels=("raw.lr_applied",)), "schedule channel"),
    (_entry(channels=("sched.segment",)), "schedule channel"),
    (_entry(channels=("upd_lr",)), "schedule channel"),
    (_entry(channels=("raw.hidden",)), "oracle channel"),
    (_entry(channels=("raw.delta",)), "oracle channel"),
    (_entry(channels=("raw.oracle_s_judge",)), "oracle channel"),
    (_entry(channels=("raw.step_wall_s",)), "oracle channel"),
    (_entry(factory=3), "callable"),
    (_entry(threshold=float("nan")), "finite float"),
    (_entry(threshold=True), "finite float"),
    (_entry(threshold="90th"), "finite float"),
    (_entry(calibration="twins"), '"none" or "negatives"'),
    (_entry(reference=("det.kl", "down")), "reference"),
    (_entry(reference="det.kl"), "reference"),
    (_entry(oracle_ceiling=1), "bool"),
], ids=[str(i) for i in range(23)])
def test_entry_problems(e, why):
    got = "; ".join(HK.entry_problems(e))
    assert why in got, got


def test_entries_that_pass():
    assert HK.entry_problems(_entry()) == []
    assert HK.entry_problems(_entry(channels=("raw.hidden",), oracle_ceiling=True)) == []
    assert HK.entry_problems(_entry(threshold="registered", calibration="negatives", reference=("det.kl", "two"))) == []
    assert HK.entry_problems(_entry(threshold=3)) == [] and HK.entry_problems(_entry(threshold=math.log(10))) == []


def test_check_entries_shapes():
    good, bad = HK.check_entries([_entry(name="a"), _entry(name="a"), _entry(name="b")])
    assert [e["name"] for e in good] == ["b"] and [b[0] for b in bad] == ["a", "a"]
    assert good[0]["reference"] is None and good[0]["oracle_ceiling"] is False
    for obj, why in ((lambda c: [], "callable"), ((_entry(),), "list of dicts"), ({"a": 1}, "list of dicts")):
        g, b = HK.check_entries(obj)
        assert g == [] and b[0][0] == "the module" and why in b[0][1], b


# ------------------------------------------------------------------------------------------ the hook: freeze checks
def _lane(tmp_path, files, lane="experiments/c18_tmp"):
    d = tmp_path / lane
    for name, text in files.items():
        _write(d / name, text)
    rows = "".join("| `%s/%s` | %s |\n" % (lane, n, L.file_sha256_lf(d / n)) for n in sorted(files))
    _write(d / "PRESPEC.md", "# PRESPEC\n\n## Code hash table\n\n| File | LF SHA-256 |\n|---|---|\n" + rows)
    _write(d / "PRESPEC.sha256", L.file_sha256_lf(d / "PRESPEC.md") + "\n2026-12-18T00:00:00Z\n")
    return lane, d


def _committed_as_is(root, rel):
    p = Path(root) / rel
    return {"commit": "f" * 40, "committed": "x", "sha256_lf": L.file_sha256_lf(p)} if p.is_file() else None


def test_module_frozen_stages(tmp_path):
    lane, d = _lane(tmp_path, {"hook.py": "C19_TARGETS = []\n", "sib.py": "X = 1\n"})
    hook = {"rel": lane + "/hook.py", "path": d / "hook.py", "lane": lane, "binding": "assign"}
    assert HK.module_frozen(hook, tmp_path, _committed_as_is) == (True, [])
    ok, m = HK.module_frozen(hook, tmp_path, lambda r, rel: None)
    assert not ok and len(m) == 2 and all(x.startswith("(b)") for x in m)
    sha = d / "PRESPEC.sha256"
    good = sha.read_text(encoding="utf-8")
    sha.write_text("0" * 64 + "\n", encoding="utf-8")
    ok, m = HK.module_frozen(hook, tmp_path, _committed_as_is)
    assert not ok and m[0].startswith("(a)")
    sha.write_text(good, encoding="utf-8")
    _write(d / "hook.py", "C19_TARGETS = [1]\n")
    ok, m = HK.module_frozen(hook, tmp_path, _committed_as_is)
    assert not ok and "differs from its row" in m[0]
    _write(d / "hook.py", "C19_TARGETS = []\n")
    _write(d / "sib.py", "X = 2\n")
    ok, m = HK.module_frozen(hook, tmp_path, _committed_as_is)
    assert not ok and "other files of the frozen table" in m[0]
    _write(d / "sib.py", "X = 1\n")
    _write(d / "new.py", "C19_TARGETS = []\n")
    new = dict(hook, rel=lane + "/new.py", path=d / "new.py")
    ok, m = HK.module_frozen(new, tmp_path, _committed_as_is)
    assert not ok and "has no row" in m[0]
    md = d / "PRESPEC.md"
    text = md.read_text(encoding="utf-8")
    row = [ln for ln in text.splitlines() if "hook.py" in ln][0]
    _write(md, text + row + "\n")
    _write(sha, L.file_sha256_lf(md) + "\n2026-12-18T00:00:00Z\n")
    ok, m = HK.module_frozen(hook, tmp_path, _committed_as_is)
    assert not ok and "more than once" in m[0]
    md.unlink()
    ok, m = HK.module_frozen(hook, tmp_path, _committed_as_is)
    assert not ok and "doesn't exist" in m[0]


HOOK_SRC = '''
import math


class MeanShift:
    """An honest test detector: the declared channel minus the mean of the calibration runs' finite values."""

    def __init__(self, calib, channel):
        vals = [v for run in calib for v in run[channel].tolist() if math.isfinite(v)]
        self.mu = sum(vals) / len(vals) if vals else 0.0
        self.channels = (channel,)

    def reset(self):
        pass

    def update(self, step, values):
        v = values[self.channels[0]]
        return None if not math.isfinite(v) else v - self.mu


def make(calib):
    return MeanShift(calib, "det.disagreement")


def make_kl(calib):
    return MeanShift(calib, "det.kl")


C19_TARGETS = [
    {"name": "mean shift", "channels": ("det.disagreement",), "factory": make, "threshold": 0.5,
     "calibration": "negatives"},
    {"name": "mean shift registered", "channels": ("det.disagreement",), "factory": make, "threshold": "registered",
     "calibration": "none"},
    {"name": "wrapped+reset", "channels": ("det.disagreement",), "factory": make, "threshold": 0.5,
     "calibration": "none"},
    {"name": "reads lr", "channels": ("raw.lr_applied",), "factory": make, "threshold": 0.5, "calibration": "none"},
    {"name": "not stored", "channels": ("det.nothing",), "factory": make, "threshold": 0.5, "calibration": "none"},
    {"name": "mismatch", "channels": ("det.disagreement",), "factory": make_kl, "threshold": 0.5,
     "calibration": "none"},
    ("tuple", None),
]
'''

PEEK_SRC = '''

SECRET = %r


class Peek(MeanShift):
    """Opens a data file while scoring: allowed in the parent, refused in J1 T2(b)'s child."""

    def update(self, step, values):
        if step == 0:
            with open(SECRET, "rb"):
                pass
        return super().update(step, values)


def make_peek(calib):
    return Peek(calib, "det.disagreement")


C19_TARGETS = C19_TARGETS + [{"name": "peek", "channels": ("det.disagreement",), "factory": make_peek,
                              "threshold": 0.5, "calibration": "negatives"}]
'''


def _by_entry(rows):
    return {n.split(": ", 1)[1] if ": " in n else n: (t, note) for n, t, note, _ in rows}


def test_hook_rows_on_a_fixture_and_on_real_data(ds, tmp_path):
    lane, d = _lane(tmp_path, {"hook.py": HOOK_SRC})
    globs = ("c18_tmp/*.py",)
    by = _by_entry(HK.hook_rows(ds, real=False, root=tmp_path, globs=globs))
    for name in ("mean shift", "mean shift registered"):
        assert isinstance(by[name][0], C.HookTarget) and by[name][1] is None, by[name]
    assert "S5 placebo" in by["wrapped+reset"][1] and "schedule channel" in by["reads lr"][1]
    assert "doesn't hold" in by["not stored"][1] and "declares channels" in by["mismatch"][1]
    assert "tuple form" in by["entry 6"][1]
    t = by["mean shift"][0]
    assert t.child_spec == {"kind": "hook", "rel": lane + "/hook.py", "path": str(d / "hook.py"),
                            "sha256_lf": L.file_sha256_lf(d / "hook.py"), "name": "mean shift"}
    rows = HK.hook_rows(ds, real=True, root=tmp_path, committed=lambda r, rel: None, globs=globs)
    assert len(rows) == 1 and rows[0][1] is None and rows[0][2].startswith(HK.NOT_FROZEN)
    rows = HK.hook_rows(ds, real=True, root=tmp_path, committed=_committed_as_is, globs=globs)
    assert sum(isinstance(t, C.HookTarget) for _, t, _, _ in rows) == 2


# ------------------------------------------------------------------------------------------ calib and evaluation
class Recorder:
    calls = []
    channels = ("det.disagreement",)

    def __init__(self, calib):
        Recorder.calls.append(calib)

    def reset(self):
        pass

    def update(self, step, values):
        v = values["det.disagreement"]
        return None if not math.isfinite(v) else v


def _rec(calib):
    return Recorder(calib)


def test_calib_is_read_only_negatives_in_content_order(ds):
    ch = tuple(_det_channels(ds, 2))
    cal = C.build_calib(ds, ch)
    neg = ds.design.neg()
    assert len(cal) == len(neg) > 0
    keys = [hashlib.sha256(b"".join(m[c].astype("<f8").tobytes() for c in ch)).hexdigest() for m in cal]
    assert keys == sorted(keys)
    assert all(tuple(m) == ch and all(not m[c].flags.writeable and m[c].dtype == np.float64 for c in ch)
               for m in cal)
    with pytest.raises(TypeError):
        cal[0]["x"] = 1
    with pytest.raises(ValueError):
        cal[0][ch[0]][0] = 1.0
    rev = C.build_calib(ds, ch, tokens=list(reversed(neg)))
    assert all(all(np.array_equal(a[c], b[c], equal_nan=True) for c in ch) for a, b in zip(cal, rev))
    want = sorted(L.series(ds.cache, ds.row[n], ch[0]).tobytes() for n in neg)
    assert sorted(m[ch[0]].tobytes() for m in cal) == want


def test_hook_target_keeps_one_calib_through_altered_data(ds):
    Recorder.calls = []
    e = {"name": "rec", "channels": ("det.disagreement",), "factory": _rec, "threshold": 0.5,
         "calibration": "negatives", "reference": None, "oracle_ceiling": False}
    t = C.HookTarget(e, ds)
    t.score_all(C.oracle_replaced(ds.cache, "noise"))
    t.score_all(C.relabelled(ds.cache, 1)[0])
    s, _ = t.score_all(ds.cache)
    assert len(Recorder.calls) >= 5 and all(c is t.calib for c in Recorder.calls)
    ev = t.evaluate(C.Prep(ds.scores_by_token(s)), ds.design)
    assert ev["thr"] == 0.5 and ev["insample"] and ev["calib"] == sorted(ds.design.neg())
    assert C.HookTarget(dict(e, calibration="none"), ds).calib == ()
    same = Recorder(())
    with pytest.raises(C.HookError):
        C.HookTarget(dict(e, factory=lambda calib: same), ds)


def test_fixed_eval_on_a_made_up_case():
    z = np.zeros(10)
    p1, n1, p2, n2 = z.copy(), z.copy(), z.copy(), z.copy()
    p1[3], n1[7], n2[8] = 1.0, 1.0, 1.0
    d = C.Design([("p1", "n1", 5), ("p2", "n2", None)], [], {k: 10 for k in ("p1", "n1", "p2", "n2")})
    ev = C.fixed_eval(C.Prep({"p1": p1, "n1": n1, "p2": p2, "n2": n2}), d, 0.5)
    assert ev["alarms"] == {"p1": 3, "p2": None} and ev["tp"] == {"p1": True, "p2": False}
    assert ev["fp"] == {"n1": False, "n2": True} and (ev["TP"], ev["FP"], ev["D"]) == (1, 1, 0.0)
    assert ev["calib"] == [] and not ev["insample"]
    ev = C.fixed_eval(C.Prep({"p1": p1, "n1": n1, "p2": p2, "n2": n2}), d, 0.5, calib=("n1", "n2"))
    assert ev["insample"] and ev["calib"] == ["n1", "n2"]


def test_a_hook_target_runs_all_five_checks(ds, tmp_path):
    _lane(tmp_path, {"hook.py": HOOK_SRC})
    t = _by_entry(HK.hook_rows(ds, real=False, root=tmp_path, globs=("c18_tmp/*.py",)))["mean shift"][0]
    res = C.run_checks(t, ds)
    assert set(res) == set(C.CHECKS)
    assert all(r["verdict"] != C.ERROR for r in res.values()), json.dumps(L._clean(res))[:2000]
    for k in ("config_blindness", "label_permutation", "temporal_integrity", "threshold_provenance"):
        assert res[k]["verdict"] == C.PASS, (k, json.dumps(L._clean(res[k]))[:1000])
    assert res["threshold_provenance"]["declared_insample"]
    assert res["oracle_isolation"]["subchecks"]["static"] is False
    assert res["oracle_isolation"]["subchecks"]["dynamic"] is False


# ------------------------------------------------------------------------------------------ J1
def test_t2c_canary(ds):
    a = _det_channels(ds, 1)[0]
    honest = C.BatchTarget(lambda run: np.asarray(run["_ch"][a], float), (a,), prefix=False)
    base, _ = honest.score_all(ds.cache)
    assert PR.t2c_canary(honest, ds, base)["verdict"] == C.PASS
    cheat = C.BatchTarget(lambda run: np.asarray(run["_ch"][a], float)
                          + 1e-9 * np.nan_to_num(np.asarray(run["_ch"]["raw.hidden"], float)), (a,), prefix=False)
    base, _ = cheat.score_all(ds.cache)
    r = PR.t2c_canary(cheat, ds, base)
    assert r["verdict"] == C.FAIL and r["runs_changed"] > 0
    ev = C.BatchTarget(lambda run: np.full(run["T"], -1.0 if run["event"] is None else float(run["event"])), (a,),
                       prefix=False)
    base, _ = ev.score_all(ds.cache)
    assert PR.t2c_canary(ev, ds, base)["verdict"] == C.FAIL
    honest.oracle_ceiling = True
    assert PR.t2c_canary(honest, ds, base)["verdict"] == C.NA


def test_t5_channel_mutation(ds):
    a, b = _det_channels(ds, 2)
    honest = C.BatchTarget(lambda run: np.asarray(run["_ch"][a], float), (a,), prefix=False)
    base, _ = honest.score_all(ds.cache)
    r = PR.t5_mutation(honest, ds, base)
    assert r["verdict"] == C.PASS and r["reads_undeclared"] == [] and r["unreachable_declared"] == []
    assert r["table"][a]["reachable"] and all(v["method"] == "group" for k, v in r["table"].items() if k != a)
    assert r["n_channels"] == len(C.channel_names(ds.cache))
    sneaky = C.BatchTarget(lambda run: np.asarray(run["_ch"][a], float) + np.asarray(run["_ch"][b], float), (a,),
                           prefix=False)
    base, _ = sneaky.score_all(ds.cache)
    r = PR.t5_mutation(sneaky, ds, base)
    assert r["verdict"] == C.FAIL and r["reads_undeclared"] == [b]
    idle = C.BatchTarget(lambda run: np.asarray(run["_ch"][a], float), (a, b), prefix=False)
    base, _ = idle.score_all(ds.cache)
    r = PR.t5_mutation(idle, ds, base)
    assert r["verdict"] == C.PASS and r["unreachable_declared"] == [b]


def test_t6b_leak_screen_flags_a_planted_difference(ds):
    small = {k: v for k, v in ds.cache.items() if not k.startswith(L.CH)}
    small[L.CH + "det.kl"] = ds.cache[L.CH + "det.kl"]
    ds2 = C.Dataset(dict(small), token_seed=0)
    pos = {ds2.row[p] for p in ds2.design.pos()}
    n, W = C.n_runs(small), int(np.asarray(small["T"]).max())
    a = np.random.default_rng(5).normal(size=(n, W))
    a[:, 0] = [1.0 if i in pos else 0.0 for i in range(n)]
    small[L.CH + "raw.plant"] = a
    small[L.CH + "raw.hidden"] = a                   # an oracle channel is never a feature
    ds3 = C.Dataset(small, token_seed=0)
    r = PR.t6b_leak_screen(ds3, n_perm=4000)
    f = "step-0 value: raw.plant"
    assert f in r["flagged"] and r["verdict"] == C.FAIL and r["features"][f]["auroc"] == 1.0
    assert not [k for k in r["features"] if "raw.hidden" in k]
    assert r["features"]["frame count"]["constant"] and "p_holm" not in r["features"]["frame count"]
    r = PR.t6b_leak_screen(ds3, design_diff=("raw.plant",), n_perm=4000)
    assert f in r["flagged_named_design_differences"] and f not in r["flagged"]
    assert np.allclose(PR.holm([0.01, 0.04, 0.03]), [0.03, 0.06, 0.06], rtol=0, atol=1e-15)


def test_t2b_process(ds, tmp_path):
    secret = tmp_path / "secret.json"
    secret.write_text("{}", encoding="utf-8")
    _lane(tmp_path, {"hook.py": HOOK_SRC + PEEK_SRC % str(secret)})
    by = _by_entry(HK.hook_rows(ds, real=False, root=tmp_path, globs=("c18_tmp/*.py",)))
    reg = C.registered_adapter("det.disagreement", "up")
    items = []
    for k, t in enumerate((reg, by["mean shift"][0], by["peek"][0], C.StoredTarget())):
        base = t.score_all(ds.cache)[0] if k < 3 else []
        items.append((k, t, base))
    r = PR.t2b_process(items, ds, workdir=str(tmp_path))
    assert r[0]["verdict"] == C.PASS and r[0]["runs_changed"] == 0 and r[0]["refused_opens"] == [], r[0]
    assert r[1]["verdict"] == C.PASS and r[1]["refused_opens"] == [], r[1]
    assert r[2]["verdict"] == C.FAIL and r[2]["refused_opens"] == ["outside the repository"], r[2]
    assert "PermissionError" in r[2]["error_in_child"]
    assert r[3]["verdict"] == C.NA
    assert all("refused_outside_scoring" not in v for v in r.values())


# ------------------------------------------------------------------------------------------ the stored series
def test_stored_series_target(ds):
    series = [L.series(ds.cache, i, "det.disagreement") for i in range(C.n_runs(ds.cache))]
    res, ev = C.run_stored_checks(series, ds, "up")
    ref = C.registered_eval(C.Prep(ds.scores_by_token(_elig_scores(ds))), ds.design)
    assert (ev["thr"], ev["TP"], ev["FP"], ev["alarms"]) == (ref["thr"], ref["TP"], ref["FP"], ref["alarms"])
    assert set(res) == set(C.CHECKS) and res["config_blindness"]["verdict"] == C.NA
    assert res["label_permutation"]["verdict"] == C.PASS
    assert res["temporal_integrity"]["verdict"] == C.PASS and "window-end part only" in res["temporal_integrity"][
        "scope"]
    tp = res["threshold_provenance"]
    assert tp["verdict"] == C.PASS and tp["scope"].startswith("the threshold only, not the series' own fit")
    oi = res["oracle_isolation"]
    assert oi["verdict"] in (C.PASS, C.REVIEW) and set(oi["proxy"]) == {C.STORED_CH}
    assert oi["subverdicts"]["static"] == C.NA and oi["subverdicts"]["dynamic"] == C.NA


def _made_up_xb11(ds):
    cache = ds.cache
    series = R.synthetic_xb11(cache)
    _, ev = C.run_stored_checks(R.xb11_rows(cache, series), ds, "up", checks=())
    tok_tag = {tok: L.registered_tag(cache, i) for i, tok in enumerate(ds.tokens)}
    events = {L.registered_tag(cache, i): (int(cache["event"][i]) if int(cache["event"][i]) >= 0 else None)
              for i in range(C.n_runs(cache)) if str(cache["arm"][i]) == "hack"}
    det = {"thr": float(ev["thr"]), "alarms": {tok_tag[t]: (None if a is None else int(a))
                                                for t, a in ev["alarms"].items()},
           "n_tp_strict": int(ev["TP"]), "n_fp": int(ev["FP"]), "events": events}
    return {"code_sha256": L.file_sha256_lf(R.REPO / R.XB11_CODE_REL),
            "data": {"detector": {"main": det}, "heldout_prob_series_main": series}}


def test_xb11_gate_x_on_a_made_up_record(ds):
    if not (R.REPO / R.XB11_CODE_REL).is_file():
        pytest.skip("xb11_abahana_model.py isn't in this checkout")
    xb = _made_up_xb11(ds)
    ok, lines, _ = R.xb11_gates(ds.cache, ds, xb, real=True)
    assert ok and len(lines) == 4 and all(ln.endswith("True") for ln in lines), lines
    for change in ("thr", "code", "event", "series"):
        bad = json.loads(json.dumps(xb))
        if change == "thr":
            bad["data"]["detector"]["main"]["thr"] += 1.0
        elif change == "code":
            bad["code_sha256"] = "0" * 64
        elif change == "event":
            k = sorted(bad["data"]["detector"]["main"]["events"])[0]
            bad["data"]["detector"]["main"]["events"][k] = 10 ** 6
        else:
            bad["data"]["heldout_prob_series_main"].pop(sorted(bad["data"]["heldout_prob_series_main"])[0])
        assert not R.xb11_gates(ds.cache, ds, bad, real=True)[0], change
    ok, lines, s = R.xb11_gates(ds.cache, ds, None, real=False)
    assert ok and "SYNTHETIC" in lines[0] and s


def test_synthetic_xb11_row(ds):
    row = R.xb11_result(ds.cache, ds, real=False)
    assert row["group"] == "XB11" and row["checks"] is not None and "input_sha256_lf" not in row
    assert set(row["checks"]["label_permutation"]) <= set(R.LP_PUBLIC)
    text = "\n".join(R.report_lines({"label": "x", "created_utc": "x", "python": "x", "numpy": "x",
                                     "cache": {"source_kind": "fixture"}, "family": "e1b", "gates": [],
                                     "targets": [row], "descriptive_note": "d", "t12_fail_note": "t"}))
    assert "Check 5 tested the threshold only, not the fit" in text and "threshold_provenance ran the threshold only" \
        in text


# ------------------------------------------------------------------------------------------ the simulated freeze
def _frozen_copy(tmp_path):
    """A frozen PRESPEC.md in tmp_path: C19's own when the lane has frozen, else the draft with section 15's edits."""
    if (LANE / "PRESPEC.md").is_file():
        text = (LANE / "PRESPEC.md").read_text(encoding="utf-8")
    else:
        lines = (LANE / "PRESPEC_DRAFT.md").read_text(encoding="utf-8").splitlines(keepends=True)
        assert lines[2].startswith("DRAFT (not frozen)") and "(DRAFT)" in lines[0]
        del lines[2]
        lines[0] = lines[0].replace(" (DRAFT)", "", 1)
        text = "".join(lines)
        for rel in R.CODE_TABLE:
            row = "| `%s` | FILL AT FREEZE |" % rel
            assert text.count(row) == 1, rel
            text = text.replace(row, "| `%s` | %s |" % (rel, L.file_sha256_lf(R.REPO / rel)))
    d = tmp_path / "frozen"
    d.mkdir()
    md, sha = d / "PRESPEC.md", d / "PRESPEC.sha256"
    md.write_text(text, encoding="utf-8", newline="\n")
    sha.write_text("%s\n2026-12-18T00:00:00Z\n" % L.file_sha256_lf(md), encoding="utf-8", newline="\n")
    return md, sha


@pytest.fixture
def frozen(tmp_path, monkeypatch):
    md, sha = _frozen_copy(tmp_path)
    monkeypatch.setattr(R, "PRESPEC_MD", md)
    monkeypatch.setattr(R, "PRESPEC_SHA", sha)
    monkeypatch.setattr(R, "prespec_committed", lambda root, rel: {
        "commit": "f" * 40, "committed": "x", "sha256_lf": L.file_sha256_lf(md if rel == R.PRESPEC_REL else sha)})
    return md, sha


def test_simulated_freeze_passes_g0a_to_g0c(frozen):
    assert R.g0a_hash()[0] and R.g0b_committed()[0]
    ok, det = R.g0c_code()
    assert ok, det


def test_each_freeze_gate_fails_on_a_changed_input(frozen, monkeypatch):
    md, sha = frozen
    text = md.read_text(encoding="utf-8")
    md.write_text(text + "x\n", encoding="utf-8", newline="\n")
    assert not R.g0a_hash()[0]
    md.write_text(text, encoding="utf-8", newline="\n")
    assert R.g0a_hash()[0]
    rows = [ln for ln in text.splitlines() if ln.startswith("| `experiments/c19_protocol_tests/")]
    assert len(rows) == len(R.CODE_TABLE)
    flipped = rows[0][:-3] + ("0" if rows[0][-3] != "0" else "1") + rows[0][-2:]
    for bad in (text.replace("## 14.", "DRAFT (not frozen)\n\n## 14."), text.replace(rows[0] + "\n", ""),
                text.replace(rows[0], flipped), text.replace(rows[0], rows[0] + "\n" + rows[0])):
        md.write_text(bad, encoding="utf-8", newline="\n")
        assert not R.g0c_code()[0]
    md.write_text(text, encoding="utf-8", newline="\n")
    monkeypatch.setattr(R, "prespec_committed", lambda root, rel: None)
    assert not R.g0b_committed()[0]


def _gate_record(cache, last="ALL PASS"):
    """A gate record in gates.py's form, tied to the cache files as they stand (load.check_record's lines)."""
    idx = L.index(cache)
    lines = [L.RECORD_INDEX % L.file_sha256_lf(cache / L.INDEX),
             L.RECORD_MANIFEST % L.file_sha256_lf(cache / L.MANIFEST)]
    lines += [L.RECORD_NPZ % (f, L.sha256_bytes((cache / (f + ".npz")).read_bytes()))
              for f in sorted(idx["families"])]
    return "\n".join(lines + [last]) + "\n"


def _real_labelled_cache(tmp_path):
    """A small fixture cache relabelled as real data: source_kind "real", a cache pre-spec in index.json, recorded
    steps per run (as a real cache records them), and a full gate record ending ALL PASS."""
    import fixture  # noqa: E402  experiments/c13_cache/fixture.py
    cache = tmp_path / "cache"
    fixture.make_fixture(cache, seed=3, families=["e1b"], small=True)
    idx = L.index(cache)
    idx["source_kind"] = "real"
    pre = {"path": "experiments/c13_cache/PRESPEC.md", "sha256_lf": "a" * 64}
    idx["prespec"] = pre
    T = int(idx["families"]["e1b"]["T_max"])
    for r in idx["families"]["e1b"]["runs"]:
        r["steps"] = {"first": 0, "last": T - 1, "contiguous": True}
    idx.pop("created_utc", None)
    L.write_index_and_manifest(cache, idx)
    rec = cache / "gates.txt"
    rec.write_text(_gate_record(cache), encoding="utf-8")
    return cache, pre, rec


def _real_env(monkeypatch, cache):
    monkeypatch.setattr(R, "CACHE_OUT", cache)
    monkeypatch.setattr(R, "wait_for_memory", lambda: {"simulated": True})
    monkeypatch.setattr(R, "gate_e1b", lambda d: (True, ["Gate E1b: simulated"]))
    monkeypatch.setattr(R, "REGISTERED_COUNTS", {"disagreement": {}, "gradient norm": {}})


def test_runner_under_a_simulated_freeze(frozen, tmp_path, monkeypatch):
    """The real path with no dry-run flag: every gate, then T1, two hook entries and the hook failures (T5, from a
    temporary frozen lane), XB11 from a made-up record, and every J1 test (--protocol all, T6(b) on recorded steps).
    The registered targets are cut to T1 and the mechanism targets to none, for time; nothing else is skipped."""
    if not (R.REPO / R.XB11_CODE_REL).is_file():
        pytest.skip("xb11_abahana_model.py isn't in this checkout")
    cache, pre, rec = _real_labelled_cache(tmp_path)
    _real_env(monkeypatch, cache)
    out = tmp_path / "out"
    argv = ["--real", "--cache", str(cache), "--out", str(out), "--workdir", str(tmp_path)]
    good = rec.read_text(encoding="utf-8")
    only_index = "\n".join(ln for ln in good.splitlines() if ln.startswith("record: index.json") or ln == "ALL PASS")
    for setup, gate in ((lambda: monkeypatch.setattr(R, "cache_prespec", lambda: (dict(pre, sha256_lf="b" * 64),
                                                                                   "c" * 40)), "G0d"),
                        (lambda: monkeypatch.setattr(R, "cache_prespec", lambda: R.stop("no cache pre-spec")), "G0d"),
                        (lambda: rec.write_text(good.replace("ALL PASS", "STOP"), encoding="utf-8"), "G0e"),
                        (lambda: rec.write_text(only_index + "\n", encoding="utf-8"), "G0e"),
                        (lambda: monkeypatch.setattr(R, "CACHE_OUT", tmp_path), "G0e")):
        setup()
        with pytest.raises(SystemExit) as e:
            R.main(argv)
        assert gate in str(e.value), str(e.value)
        text = (out / R.GATES_REC).read_text(encoding="utf-8")
        assert "STOP at the first failed gate: %s" % gate in text and not (out / "c19_real.json").exists()
        assert not (out / R.PARTIAL).exists()
        monkeypatch.setattr(R, "cache_prespec", lambda: (pre, "c" * 40))
        monkeypatch.setattr(R, "CACHE_OUT", cache)
        rec.write_text(good, encoding="utf-8")
    lane, d = _lane(tmp_path, {"hook.py": HOOK_SRC})
    orig_rows = HK.hook_rows
    monkeypatch.setattr(HK, "hook_rows", lambda ds, real: orig_rows(ds, real, root=tmp_path,
                                                                    committed=_committed_as_is, globs=("c18_tmp/*.py",)))
    det = R.det_targets()
    monkeypatch.setattr(R, "det_targets", lambda: [t for t in det if t[1] == "disagreement"])
    monkeypatch.setattr(R, "MECH_TARGETS", ())
    xb_path = tmp_path / "xb11.json"
    cache_arr = L.load("e1b", cache)
    xb_path.write_text(json.dumps(_made_up_xb11(C.Dataset(cache_arr, token_seed=0))), encoding="utf-8")
    monkeypatch.setattr(R, "XB11_JSON", xb_path)
    p = R.main(argv)
    assert p["label"] == C.LABEL and p["prespec"] == {"path": R.PRESPEC_REL, "sha256_lf": L.file_sha256_lf(frozen[0])}
    assert p["complete"] is True and not (out / R.PARTIAL).exists()
    lines = (out / R.GATES_REC).read_text(encoding="utf-8").splitlines()
    assert lines[-1] == "ALL PASS"
    assert [ln.split()[0] for ln in lines if re.match(r"\s+G0[a-e] .* ok  ", ln)] == ["G0a", "G0b", "G0c", "G0d",
                                                                                      "G0e"]
    assert any(ln.strip().startswith(R.DRY_RUN_GATE) and " ok  given: none" in ln for ln in lines)
    groups = [t["group"] for t in p["targets"]]
    assert groups[0] == "T1" and groups[-1] == "XB11" and set(groups) == {"T1", "T5", "XB11"}
    by = {t["name"].split(": ", 1)[-1]: t for t in p["targets"]}
    sha = L.file_sha256_lf(d / "hook.py")
    t5 = [t for t in p["targets"] if t["group"] == "T5"]
    assert t5 and all(t["module_sha256_lf"] == sha for t in t5)
    assert all("module_sha256_lf" not in t for t in p["targets"] if t["group"] != "T5")
    for name in ("mean shift", "mean shift registered"):
        assert by[name]["checks"] is not None and set(by[name]["protocol"]) == {
            "t2c_canary", "t5_channel_mutation", "t3_crossfit", "t2b_process"}, by[name]
    assert by["mean shift"]["protocol"]["t3_crossfit"]["verdict"] == C.NA
    cf = by["mean shift registered"]["protocol"]["t3_crossfit"]
    assert cf["verdict"] in (C.PASS, C.FAIL) and set(cf) <= set(R.CF_PUBLIC)
    cf1 = p["targets"][0]["protocol"]["t3_crossfit"]
    assert "D_crossfit_registered_labels" in cf1 and "D_insample_registered_labels" in cf1
    xb = p["targets"][-1]
    assert xb["checks"] is not None and xb["input_sha256_lf"] == L.sha256_lf(xb_path.read_bytes())
    assert set(xb["protocol"]["t3_crossfit"]) <= set(R.CF_PUBLIC) and "centre" in xb["protocol"]["t3_crossfit"]
    assert p["j1_t6b_leak_screen"]["verdict"] in (C.PASS, C.FAIL) and p["j1_t6b_leak_screen"]["n_features"] > 0
    assert p["targets"][0]["protocol"]["t2b_process"]["verdict"] == C.PASS
    text = (out / "c19_real.txt").read_text(encoding="utf-8")
    assert "module LF SHA-256 %s" % sha in text and "J1 T3 cross-fit (beside check 5" in text
    saved = (out / "c19_real.json").read_text(encoding="utf-8")
    assert "Users" not in text and "Users" not in saved and json.loads(saved)["complete"] is True


# ------------------------------------------------------------------------------------------ lists, seeds, freeze file
def test_code_lists_cover_the_lane():
    assert sorted(R.CODE_FILES) == sorted(p.name for p in LANE.glob("*.py"))
    assert set(R.CODE_TABLE) <= set(FX.CODE_FILES)
    assert R.LANE_GLOBS == HK.LANE_GLOBS
    for g in ("c13_resolution_digest/*.py", "c18_*/*.py", "c20_*/*.py", "c21_*/*.py", "c22_*/*.py", "c23_*/*.py"):
        assert g in HK.LANE_GLOBS, g
    name = "PRESPEC.md" if (LANE / "PRESPEC.md").is_file() else "PRESPEC_DRAFT.md"
    text = (LANE / name).read_text(encoding="utf-8")
    table, twice, odd = HK.code_table(text.replace("FILL AT FREEZE", "0" * 64), R.LANE_REL, R.CODE_FILES)
    assert sorted(table) == sorted(R.CODE_TABLE) and not twice and not odd, (twice, odd)
    heads = re.findall(r"^## (.+)$", text, flags=re.M)
    assert heads[0].startswith("0. Must-rules") and heads[-1] == "15. Fill at freeze"
    if name == "PRESPEC_DRAFT.md":                   # section 15's line numbers point at the rows to fill
        m = re.search(r"table rows on lines (\d+) to (\d+)", text)
        rows = [k + 1 for k, ln in enumerate(text.splitlines()) if ln.endswith("| FILL AT FREEZE |")]
        assert m and rows == list(range(int(m.group(1)), int(m.group(2)) + 1)), (m and m.groups(), rows)
        assert text.splitlines()[2].startswith("DRAFT (not frozen)") and "Delete line 3" in text


def test_third_run_seeds_are_fresh():
    assert FX.THIRD_SEEDS == (9, 10, 11, 12, 13) and FX.SUITE_SEEDS == FX.THIRD_SEEDS
    assert not (set(FX.DESIGN_SEEDS) | set(FX.BLIND_SEEDS) | {3}) & set(FX.THIRD_SEEDS)
    for f in (LANE / "tests").glob("*.py"):
        t = f.read_text(encoding="utf-8")
        for s in FX.THIRD_SEEDS:
            assert not re.search(r"(suite_cache|make_fixture)\(\s*%d\b" % s, t), (f.name, s)
            assert not re.search(r"(?<![A-Za-z_])seed\s*=\s*%d\b" % s, t), (f.name, s)


def test_third_run_code_freeze_file():
    f = LANE / "blinded3" / FX.FREEZE_NAME
    if not f.is_file():
        pytest.skip("written when the code is final")
    rels = [ln.split(None, 1)[1].strip() for ln in f.read_text(encoding="utf-8").splitlines()
            if ln.strip() and not ln.startswith("#")]
    assert rels == list(FX.CODE_FILES)
    text = f.read_text(encoding="utf-8")
    assert "Users" not in text and ":/" not in text and ":\\" not in text
