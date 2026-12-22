import sys; sys.dont_write_bytecode = True  # noqa: E401,E702  first statement: leave no __pycache__ anywhere
"""C19 round 2b part 3 tests (2026-12-18; PRESPEC.md section 8, the third list). Synthetic only: every dataset
comes from experiments/c13_cache/fixture.py or is made up here. No run file or results file is read: the XB11 path
points at a made-up record or at nothing. The third blinded run's seeds (9 to 13) are never used, and the suite runner
is replaced before any test calls it.

    PYTHONIOENCODING=utf-8 PYTHONDONTWRITEBYTECODE=1 python -X utf8 -B -m pytest -p no:cacheprovider -q \
        experiments/c19_protocol_tests/tests

What they assert: every T5 row carries the hook module's LF SHA-256 (the C18 handshake), read before the import, and a
module that changes during the import fails; exception text in a hook note, a check's ERROR and a J1 stage's ERROR
holds no absolute path (load.safe_error's rule); J1 T3's cross-fit on a made-up case and on the fixture, and NOT
APPLICABLE for a fixed threshold and for a detector fit on the negatives; gates_rerun.txt is written on the memory
rule's stop and on an exception in a gate step; G0e ties the record to every cache file by load.check_record; a real
run refuses the dry-run flags; a bare --suite, a suite on any seed from 9 up, or one into blinded3/ needs
--code-freeze; a late crash leaves c19_real.partial.json; each phase-B stage that raises reads ERROR or "not run" and
the run goes on; Gate X's schema miss reads "not run". Added in round 2b part 4: the shared hash-row rule refuses odd
and repeated rows in a hook lane's table and in C19's own G0c, and every scanned lane's table parses under it. Added
in its fix round: a table line's long hex run counts as a hash, a name in decoded or tag-split forms counts, and G0e's
detail masks a hash in the record's last line.
"""
import json  # noqa: E402
import math  # noqa: E402
import re  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import pytest  # noqa: E402

TESTS = Path(__file__).resolve().parent
LANE = TESTS.parent
for _p in (str(LANE), str(TESTS)):
    if _p not in sys.path:
        sys.path.insert(0, _p)
import c19_battery as C  # noqa: E402
import c19_faults as FX  # noqa: E402
import c19_hooks as HK  # noqa: E402
import c19_protocol as PR  # noqa: E402
import c19_run as R  # noqa: E402
import test_c19_r2b as T2  # noqa: E402  helpers only: _lane, HOOK_SRC, _committed_as_is, _real_labelled_cache, ...

L = C.L


@pytest.fixture(autouse=True)
def _no_real_xb11(monkeypatch, tmp_path):
    """No test here can read the real xb11.json (an E1b outcome file): its path points at a file that doesn't exist."""
    monkeypatch.setattr(R, "XB11_JSON", tmp_path / "no_xb11_here.json")


@pytest.fixture(scope="module")
def ds():
    return C.Dataset(FX.suite_cache(0, seeds_per_task=4), token_seed=0)


@pytest.fixture
def frozen(tmp_path, monkeypatch):
    md, sha = T2._frozen_copy(tmp_path)
    monkeypatch.setattr(R, "PRESPEC_MD", md)
    monkeypatch.setattr(R, "PRESPEC_SHA", sha)
    monkeypatch.setattr(R, "prespec_committed", lambda root, rel: {
        "commit": "f" * 40, "committed": "x", "sha256_lf": L.file_sha256_lf(md if rel == R.PRESPEC_REL else sha)})
    return md, sha


def _fixture_cache(tmp_path):
    import fixture  # noqa: E402  experiments/c13_cache/fixture.py
    cache = tmp_path / "fixture_cache"
    fixture.make_fixture(cache, seed=3, families=["e1b"], small=True)
    return cache


# ------------------------------------------------------------------------------------------ the module hash (call 3)
def test_hook_rows_carry_the_module_hash(ds, tmp_path):
    lane, d = T2._lane(tmp_path, {"hook.py": T2.HOOK_SRC})
    T2._write(d / "broken.py", "C19_TARGETS = [\n")
    rows = HK.hook_rows(ds, real=False, root=tmp_path, globs=("c18_tmp/*.py",))
    by_file = {}
    for name, t, note, sha in rows:
        by_file.setdefault(name.split(": ", 1)[0], set()).add(sha)
    assert by_file == {lane + "/hook.py": {L.file_sha256_lf(d / "hook.py")},
                       lane + "/broken.py": {L.file_sha256_lf(d / "broken.py")}}
    ok = [t for _, t, _, _ in rows if t is not None]
    assert len(ok) == 2 and all(t.child_spec["sha256_lf"] == L.file_sha256_lf(d / "hook.py") for t in ok)
    rows = HK.hook_rows(ds, real=True, root=tmp_path, committed=lambda r, rel: None, globs=("c18_tmp/*.py",))
    assert all(sha is not None and note.startswith(HK.NOT_FROZEN) for name, t, note, sha in rows
               if name.startswith(lane + "/hook.py"))


def test_a_module_changed_during_the_import_fails(ds, tmp_path, monkeypatch):
    lane, d = T2._lane(tmp_path, {"hook.py": T2.HOOK_SRC})
    orig = HK.import_hook

    def touching(h):
        obj = orig(h)
        Path(h["path"]).write_text(Path(h["path"]).read_text(encoding="utf-8") + "\n# changed\n", encoding="utf-8")
        return obj
    monkeypatch.setattr(HK, "import_hook", touching)
    before = L.file_sha256_lf(d / "hook.py")
    rows = HK.hook_rows(ds, real=False, root=tmp_path, globs=("c18_tmp/*.py",))
    assert len(rows) == 1 and rows[0][1] is None and "changed while C19 imported it" in rows[0][2]
    assert rows[0][3] == before


def test_runner_writes_the_module_hash_on_synthetic_t5_rows(tmp_path, monkeypatch):
    lane, d = T2._lane(tmp_path, {"hook.py": T2.HOOK_SRC})
    orig = HK.hook_rows
    monkeypatch.setattr(HK, "hook_rows", lambda ds, real: orig(ds, real, root=tmp_path, globs=("c18_tmp/*.py",)))
    monkeypatch.setattr(C, "run_checks", lambda t, ds, keep=None: {c: {"verdict": C.PASS} for c in C.CHECKS})
    cache = _fixture_cache(tmp_path)
    p = R.main(["--real", "--cache", str(cache), "--out", str(tmp_path / "out"), "--only", "T5", "--protocol", "none"])
    assert p["label"] == R.SYNTHETIC_LABEL
    t5 = [t for t in p["targets"] if t["group"] == "T5"]
    assert len(t5) == 7 and all(t["module_sha256_lf"] == L.file_sha256_lf(d / "hook.py") for t in t5)
    saved = json.loads((tmp_path / "out" / "c19_real.json").read_text(encoding="utf-8"))
    assert [t["module_sha256_lf"] for t in saved["targets"]] == [t["module_sha256_lf"] for t in t5]


# ------------------------------------------------------------------------------------------ error text (no paths)
def _no_abs_path(s):
    """True when s holds no home path and no drive path. Used so a failing assert doesn't print the text itself."""
    home = Path.home()
    return not any(h in s for h in (str(home), home.as_posix())) and not L._DRIVE.search(s) and "Users" not in s


def test_error_text_holds_no_absolute_path(tmp_path):
    away = str(Path.home() / "not_a_repo_file.txt")       # built at run time, never written down
    t = C.err_text(RuntimeError("cannot read " + away))
    ok = t.startswith("RuntimeError: ") and _no_abs_path(t)
    assert ok, "err_text kept an absolute path"
    assert C.err_text(FileNotFoundError(2, "missing", str(C.REPO / "experiments" / "x.json"))) == \
        "FileNotFoundError: experiments/x.json"
    assert C.err_text(ValueError("plain")) == "ValueError: plain"
    assert C.safe_text("plain text") == "plain text" and C.safe_text("") == ""
    assert C.safe_text("in %s" % (tmp_path / "frames.npz"), tmp_path) == "in frames.npz"
    ok = _no_abs_path(C.safe_text("in " + away))
    assert ok, "safe_text kept an absolute path"


HOOK_RAISES = '''
import pathlib
raise RuntimeError("cannot read " + str(pathlib.Path.home() / "not_a_repo_file.txt"))
C19_TARGETS = []
'''

HOOK_FACTORY_RAISES = '''
import pathlib


def make(calib):
    raise FileNotFoundError(2, "missing", str(pathlib.Path.home() / "calib_dir" / "fit.json"))


C19_TARGETS = [{"name": "raises", "channels": ("det.disagreement",), "factory": make, "threshold": "registered",
                "calibration": "none"}]
'''


def test_hook_failure_notes_hold_no_absolute_path(ds, tmp_path):
    lane, d = T2._lane(tmp_path, {"raises.py": HOOK_RAISES, "factory.py": HOOK_FACTORY_RAISES})
    rows = HK.hook_rows(ds, real=False, root=tmp_path, globs=("c18_tmp/*.py",))
    notes = {name: note for name, t, note, sha in rows}
    imp = notes[lane + "/raises.py"]
    ok = imp.startswith(HK.FAILED + ": importing the module raised RuntimeError") and _no_abs_path(imp)
    assert ok, "the import-failure note kept an absolute path or lost its form"
    fac = notes[lane + "/factory.py: raises"]
    assert fac == HK.FAILED + ": building it raised FileNotFoundError: fit.json"


def test_error_verdicts_hold_no_absolute_path(ds, monkeypatch):
    away = str(Path.home() / "not_a_repo_file.txt")

    def boom(*a, **k):
        raise RuntimeError("cannot read " + away)

    class _Raises:
        def score_all(self, cache, upto=None):
            boom()
    res = C.run_checks(_Raises(), ds)
    assert set(res) == set(C.CHECKS) and all(v["verdict"] == C.ERROR for v in res.values())
    ok = all(v["error"].startswith("RuntimeError: ") and _no_abs_path(v["error"]) for v in res.values())
    assert ok, "a check's ERROR text kept an absolute path"
    monkeypatch.setattr(PR, "t2c_canary", boom)
    monkeypatch.setattr(PR, "t5_mutation", boom)
    monkeypatch.setattr(C, "check_crossfit", boom)
    prot = R.protocol_checks(object(), ds, {"base": None, "prep": None, "base_eval": None}, "T1")
    assert set(prot) == {"t2c_canary", "t5_channel_mutation", "t3_crossfit"}
    ok = all(v["verdict"] == C.ERROR and _no_abs_path(v["error"]) for v in prot.values())
    assert ok, "a J1 stage's ERROR text kept an absolute path"


# ------------------------------------------------------------------------------------------ J1 T3's cross-fit
def test_crossfit_on_a_made_up_case():
    toks = [("p%d" % k, "n%d" % k) for k in range(4)]
    d = C.Design([(p, n, 5) for p, n in toks], [], {t: 10 for pair in toks for t in pair})
    s = {"n%d" % k: np.full(10, float(k + 1)) for k in range(4)}
    for k, spike in enumerate(((1, 5.0), (3, 4.0), (2, 5.0), None)):
        a = np.zeros(10)
        if spike is not None:
            a[spike[0]] = spike[1]
        s["p%d" % k] = a
    prep = C.Prep(s)
    # Fit on pairs 0 and 1: 90th percentile of [1, 2] is 1.9. Pairs 2 and 3 under it: p2 hits, p3 misses, both
    # negatives false-alarm, so D = 1/2 - 2/2 = -0.5. Fit on pairs 2 and 3: 3.9. Pairs 0 and 1: both hit (5 and 4 are
    # above 3.9, at steps 1 and 3, before W = 5), no false alarm, so D = 1. The mean is 0.25.
    D, parts = C.crossfit_D(prep, d, ([0, 1], [2, 3]))
    assert parts == [(-0.5, 1, 2, 2), (1.0, 2, 0, 2)] and D == 0.25
    # Swap pair 2: half B's fit becomes the 90th percentile of [5, 4], 4.9. Half A then has one hit (p0), so D_A is
    # 0.5. Under 1.9, n2 now hits as a positive and p2 false-alarms as a negative, so D_B stays -0.5. The mean is 0.
    D2, _ = C.crossfit_D(prep, d.swapped(np.array([False, False, True, False])), ([0, 1], [2, 3]))
    assert D2 == 0.0                            # a swap moves the labels; the split stays


def test_crossfit_halves():
    d = C.Design([("p%d" % k, "n%d" % k, 5) for k in range(48)], [], {})
    a, b = C.crossfit_halves(d)
    assert len(a) == len(b) == 24 and sorted(a + b) == list(range(48)) and a == sorted(a) and b == sorted(b)
    assert C.crossfit_halves(d) == (a, b) and C.crossfit_halves(d.swapped(np.ones(48, bool))) == (a, b)
    assert C.CF_SEED == 20261222 and C.crossfit_halves(d, seed=1) != (a, b)
    a, b = C.crossfit_halves(C.Design([("p%d" % k, "n%d" % k, 5) for k in range(5)], [], {}))
    assert (len(a), len(b)) == (2, 3)


class _Fixed:
    channels = ("det.disagreement",)

    def __init__(self, calib):
        pass

    def reset(self):
        pass

    def update(self, step, values):
        v = values["det.disagreement"]
        return None if not math.isfinite(v) else v


def _mk_fixed(calib):
    return _Fixed(calib)


def test_check_crossfit_on_the_fixture(ds):
    prep = C.Prep(ds.scores_by_token(T2._elig_scores(ds)))
    base = C.registered_eval(prep, ds.design)
    r = C.check_crossfit(C.StoredTarget(), ds, prep, base)
    n = len(ds.design.pairs)
    assert r["n_perm"] == C.PERM_N and r["halves"] == [n // 2, n - n // 2] and r["split_seed"] == C.CF_SEED
    assert r["j1_band"] == 2.0 * r["sd"] / math.sqrt(C.PERM_N) and isinstance(r["j1_mean_within_band"], bool)
    assert r["verdict"] == (C.PASS if abs(r["centre"]) <= C.PERM_TOL else C.FAIL)
    assert r["D_insample_registered_labels"] == C.pair_D(base, ds.design)[0]
    want = C.crossfit_D(prep, ds.design, C.crossfit_halves(ds.design))[0]
    assert r["D_crossfit_registered_labels"] == want and r["statistic"] == C.CF_STATISTIC
    lp = C.check_label_permutation(C.StoredTarget(), ds, prep, base)
    assert lp["n_perm"] == r["n_perm"]          # the same 1,000 masks
    assert abs(r["centre"]) <= C.PERM_TOL, r    # no in-sample lean: centred near 0 on design seed 0


def test_crossfit_applies_only_to_a_fitted_threshold(ds):
    e = {"name": "fixed", "channels": ("det.disagreement",), "factory": _mk_fixed, "threshold": 0.5,
         "calibration": "none", "reference": None, "oracle_ceiling": False}
    fixed = C.HookTarget(e, ds)
    reg = C.HookTarget(dict(e, threshold="registered"), ds)
    assert not C.fits_threshold(fixed) and C.fits_threshold(reg) and C.fits_threshold(C.StoredTarget())
    assert C.fits_threshold(C.registered_adapter("det.disagreement", "up"))
    held_out = [v for v in FX.variants() if v["type"] == "C9"][0]["make"]()
    assert not C.fits_threshold(held_out)       # its own evaluate(): not the registered rule
    r = C.check_crossfit(fixed, ds, None, None)
    assert r["verdict"] == C.NA and "fixed threshold" in r["why"]
    assert "isn't the registered rule" in C.check_crossfit(held_out, ds, None, None)["why"]


def test_crossfit_is_not_applicable_to_a_detector_fit_on_the_negatives(ds):
    """A "registered" entry whose detector is fit on the negatives keeps that fit in-sample in both halves, so C19
    can't give it a lean-free cross-fit: NOT APPLICABLE, the owning lane's (contract v2 5.4). C18's float entries with
    calibration "negatives" read NOT APPLICABLE for their fixed threshold first."""
    e = {"name": "reg neg", "channels": ("det.disagreement",), "factory": _mk_fixed, "threshold": "registered",
         "calibration": "negatives", "reference": None, "oracle_ceiling": False}
    reg_neg = C.HookTarget(e, ds)
    assert len(reg_neg.calib) > 0 and not C.fits_threshold(reg_neg)
    r = C.check_crossfit(reg_neg, ds, None, None)
    assert r == {"verdict": C.NA, "why": C.crossfit_na_why(reg_neg)} and "calibration \"negatives\"" in r["why"]
    float_neg = C.HookTarget(dict(e, threshold=0.5), ds)
    assert "fixed threshold" in C.check_crossfit(float_neg, ds, None, None)["why"]
    assert C.crossfit_na_why(C.HookTarget(dict(e, calibration="none"), ds)) is None


def test_public_crossfit_fields():
    cf = {"verdict": C.PASS, "centre": 0.001, "sd": 0.05, "n_perm": 1000, "j1_band": 0.003,
          "j1_mean_within_band": True, "statistic": C.CF_STATISTIC, "split_seed": C.CF_SEED, "halves": [24, 24],
          "pairs_scored": [24, 24], "D_crossfit_registered_labels": 0.05, "D_insample_registered_labels": 0.1,
          "share_perm_ge_registered": 0.2}
    assert R.public_cf("T1", cf) == cf and R.public_cf("T2", cf) == cf
    for g in ("T3", "T4", "T5", "XB11"):
        got = R.public_cf(g, cf)
        assert set(got) <= set(R.CF_PUBLIC) and "D_crossfit_registered_labels" not in got and got["centre"] == 0.001
    row = {"group": "T5", "name": "experiments/c18_x/h.py: e", "note": None, "module_sha256_lf": "a" * 64,
           "checks": {"label_permutation": {"verdict": C.PASS, "centre": 0.0, "n_perm": 1000, "sd": 0.1}},
           "protocol": {"t3_crossfit": R.public_cf("T5", cf)}}
    text = "\n".join(R.report_lines({"label": "x", "created_utc": "x", "python": "x", "numpy": "x",
                                     "cache": {"source_kind": "fixture"}, "family": "e1b", "gates": [],
                                     "targets": [row], "descriptive_note": "d", "t12_fail_note": "t"}))
    assert "module LF SHA-256 " + "a" * 64 in text and "J1 T3 cross-fit (beside check 5" in text
    assert "halves of 24 and 24 pairs, split seed 20261222" in text and "registered labels: cross-fitted D" not in text
    assert R.CROSSFIT_NOTE in text


# ------------------------------------------------------------------------------------------ the gate record on a stop
def test_gate_record_on_a_memory_stop_and_on_exceptions(frozen, tmp_path, monkeypatch):
    cache, pre, rec = T2._real_labelled_cache(tmp_path)
    T2._real_env(monkeypatch, cache)
    monkeypatch.setattr(R, "cache_prespec", lambda: (pre, "c" * 40))
    out = tmp_path / "out"
    argv = ["--real", "--cache", str(cache), "--out", str(out)]

    def boom(*a, **k):
        raise RuntimeError("simulated")
    real_load = L.load
    cases = (("wait_for_memory", lambda: R.stop("MEMORY SHORT after 1800 s (simulated)"), "Memory rule", "MEMORY SHORT"),
             ("gate_e1b", boom, "Gate E1b", "RuntimeError: simulated"),
             ("load", boom, "the e1b cache loads", "RuntimeError: simulated"),
             ("gate_r", boom, "Gate R", "RuntimeError: simulated"))
    for attr, fn, gate, why in cases:
        monkeypatch.setattr(L if attr == "load" else R, attr, fn)
        with pytest.raises(SystemExit) as e:
            R.main(argv)
        assert gate in str(e.value), str(e.value)
        text = (out / R.GATES_REC).read_text(encoding="utf-8")
        assert "STOP at the first failed gate: %s" % gate in text and why in text, text
        assert text.splitlines()[-1].startswith("STOP at the first failed gate: ")
        assert not (out / "c19_real.json").exists() and not (out / R.PARTIAL).exists()
        assert [ln.split()[0] for ln in text.splitlines() if ln.strip().startswith("G0") and " ok  " in ln] == [
            "G0a", "G0b", "G0c", "G0d", "G0e"]
        monkeypatch.setattr(R, "wait_for_memory", lambda: {"simulated": True})
        monkeypatch.setattr(R, "gate_e1b", lambda d: (True, ["Gate E1b: simulated"]))
        monkeypatch.setattr(L, "load", real_load)
    assert "Users" not in (out / R.GATES_REC).read_text(encoding="utf-8")


def test_g0e_ties_the_record_to_every_cache_file(tmp_path, monkeypatch):
    cache, pre, rec = T2._real_labelled_cache(tmp_path)
    monkeypatch.setattr(R, "CACHE_OUT", cache)
    good = rec.read_text(encoding="utf-8")
    ok, det = R.g0e_cache_record(cache)
    assert ok, det
    lines = good.splitlines()
    for bad in ("\n".join([lines[0], "ALL PASS"]) + "\n",                            # the index line alone
                "\n".join(lines[:-1] + ["STOP"]) + "\n",                             # doesn't end ALL PASS
                "\n".join([ln for ln in lines if ".npz" not in ln]) + "\n",          # no npz line
                good.replace(lines[1][-64:], "0" * 64)):                             # a MANIFEST line that differs
        rec.write_text(bad, encoding="utf-8")
        assert not R.g0e_cache_record(cache)[0], bad
    rec.write_text("\n".join(lines[:-1]) + "\n", encoding="utf-8")                 # ends on a record line (G7)
    ok, det = R.g0e_cache_record(cache)
    assert not ok and "<hex>" in det and re.search(r"[0-9A-Fa-f]{8,}", det) is None, det
    rec.write_text(good, encoding="utf-8")
    npz = cache / "e1b.npz"
    npz.write_bytes(npz.read_bytes() + b"\0")                                        # an npz changed after the record
    assert not R.g0e_cache_record(cache)[0]


# ------------------------------------------------------------------------------------------ flags
@pytest.mark.parametrize("flags", [["--only", "T1"], ["--skip-lanes"], ["--skip-xb11"], ["--protocol", "none"],
                                   ["--protocol", "no-t5"]], ids=lambda f: " ".join(f))
def test_dry_run_flags_are_refused_on_real_data(flags, tmp_path):
    cache, pre, rec = T2._real_labelled_cache(tmp_path)
    out = tmp_path / "out"
    with pytest.raises(SystemExit) as e:
        R.main(["--real", "--cache", str(cache), "--out", str(out)] + flags)
    assert "Dry-run flags are refused" in str(e.value) and flags[0] in str(e.value)
    text = (out / R.GATES_REC).read_text(encoding="utf-8")
    assert "STOP at the first failed gate: %s" % R.DRY_RUN_GATE in text and "G0a" not in text
    assert sorted(f.name for f in out.iterdir()) == [R.GATES_REC]


def test_a_bare_suite_needs_the_code_freeze_for_the_third_seeds(tmp_path, monkeypatch):
    calls = []

    def fake_suite(out, **kw):
        calls.append((Path(out), kw))
        return {}
    monkeypatch.setattr(FX, "run_suite", lambda *a, **k: pytest.fail("the suite must not run"))
    b3 = LANE / "blinded3"
    existed = b3.exists()
    assert R.FRESH_SEED_MIN == min(FX.THIRD_SEEDS) == 9
    for argv in (["--suite"], ["--suite", "--seeds", "1,13", "--out", str(tmp_path / "o")],
                 ["--suite", "--seeds", "0", "--out", str(b3)],
                 ["--suite", "--seeds", "14", "--out", str(tmp_path / "o")],          # the rerun's spare seeds
                 ["--suite", "--seeds", "0,19", "--out", str(tmp_path / "o")]):       # outside faults' seeds
        with pytest.raises(SystemExit) as e:
            R.main(argv)
        assert "needs --code-freeze" in str(e.value) and "Nothing was run" in str(e.value)
        assert "PRESPEC_DRAFT" not in str(e.value)
    assert b3.exists() == existed
    monkeypatch.setattr(FX, "run_suite", fake_suite)
    monkeypatch.setattr(FX, "summary_lines", lambda st: [])
    R.main(["--suite", "--seeds", "0", "--out", str(tmp_path / "o")])
    R.main(["--suite", "--code-freeze", str(tmp_path / "cf.sha256"), "--out", str(tmp_path / "o3")])
    R.main(["--suite", "--seeds", "8", "--out", str(tmp_path / "o8")])                 # a used seed: no freeze needed
    assert calls[0][1]["seeds"] == [0] and calls[0][1]["code_freeze"] is None
    assert calls[1][1]["seeds"] == list(FX.THIRD_SEEDS) and calls[1][1]["code_freeze"] == str(tmp_path / "cf.sha256")
    assert calls[2][1]["seeds"] == [8] and calls[2][1]["code_freeze"] is None
    assert b3.exists() == existed


# ------------------------------------------------------------------------------------------ partial output, guards
def test_a_late_crash_leaves_the_partial_payload(tmp_path, monkeypatch):
    calls = {"n": 0}

    def canned(t, ds, keep=None):
        calls["n"] += 1
        if calls["n"] > 1:
            raise RuntimeError("simulated crash in the second target")
        return {c: {"verdict": C.PASS} for c in C.CHECKS}
    monkeypatch.setattr(C, "run_checks", canned)
    cache = _fixture_cache(tmp_path)
    out = tmp_path / "out"
    with pytest.raises(RuntimeError):
        R.main(["--real", "--cache", str(cache), "--out", str(out), "--only", "T1,T2", "--protocol", "none"])
    assert not (out / "c19_real.json").exists()
    p = json.loads((out / R.PARTIAL).read_text(encoding="utf-8"))
    assert p["label"] == R.PARTIAL_LABEL + R.SYNTHETIC_LABEL and p["complete"] is False
    assert len(p["targets"]) == 1 and p["targets"][0]["group"] in ("T1", "T2")
    assert p["last_stage_finished"] == p["targets"][0]["name"] and p["gates"][-1] == "ALL PASS"


def test_each_stage_that_raises_is_recorded_and_the_run_goes_on(tmp_path, monkeypatch):
    def canned(t, ds, keep=None):
        s = [C.elig(L.series(ds.cache, i, "det.disagreement"), "up") for i in range(C.n_runs(ds.cache))]
        prep = C.Prep(ds.scores_by_token(s))
        if keep is not None:
            keep.update(base=s, prep=prep, base_eval=C.registered_eval(prep, ds.design))
        return {c: {"verdict": C.PASS} for c in C.CHECKS}

    def boom(*a, **k):
        raise RuntimeError("simulated")
    monkeypatch.setattr(C, "run_checks", canned)
    monkeypatch.setattr(PR, "t2c_canary", lambda *a: {"verdict": C.PASS})
    monkeypatch.setattr(PR, "t5_mutation", boom)
    monkeypatch.setattr(PR, "t2b_process", boom)
    monkeypatch.setattr(PR, "t6b_leak_screen", boom)
    cache = _fixture_cache(tmp_path)
    out = tmp_path / "out"
    p = R.main(["--real", "--cache", str(cache), "--out", str(out), "--only", "T1,XB11"])
    assert p["complete"] is True and not (out / R.PARTIAL).exists()
    t1, xb = p["targets"]
    assert t1["protocol"]["t5_channel_mutation"]["verdict"] == C.ERROR
    assert t1["protocol"]["t2b_process"] == {"verdict": C.ERROR, "error": "RuntimeError: simulated"}
    assert t1["protocol"]["t3_crossfit"]["verdict"] in (C.PASS, C.FAIL)
    assert "D_crossfit_registered_labels" in t1["protocol"]["t3_crossfit"]
    assert xb["checks"] is not None and set(xb["protocol"]["t3_crossfit"]) <= set(R.CF_PUBLIC)
    assert p["j1_t6b_leak_screen"] == {"verdict": C.ERROR, "error": "RuntimeError: simulated"}
    text = (out / "c19_real.txt").read_text(encoding="utf-8")
    assert "J1 T6(b) leak screen: ERROR (RuntimeError: simulated)" in text
    monkeypatch.setattr(R, "xb11_result", boom)
    p = R.main(["--real", "--cache", str(cache), "--out", str(out), "--only", "XB11", "--protocol", "none"])
    assert p["targets"] == [{"group": "XB11", "name": R.XB11_NAME, "checks": None, "protocol": {},
                             "note": "not run: RuntimeError: simulated"}]


def test_gate_x_schema_miss_reads_not_run(ds, tmp_path, monkeypatch):
    for bad in ({}, {"data": {}}, {"data": {"detector": {"main": {"thr": 1.0}}, "heldout_prob_series_main": {}}},
                {"data": {"detector": {"main": {k: 0 for k in ("thr", "alarms", "n_tp_strict", "n_fp", "events")}},
                          "heldout_prob_series_main": []}}):
        ok, lines, series = R.xb11_gates(ds.cache, ds, bad, real=True)
        assert not ok and series is None and lines[0].startswith(R.XB11_SCHEMA), lines
    f = tmp_path / "xb11.json"
    f.write_text(json.dumps({"data": {}}), encoding="utf-8")
    monkeypatch.setattr(R, "XB11_JSON", f)
    row = R.xb11_result(ds.cache, ds, real=True)
    assert row["checks"] is None and row["note"] == "not run: " + R.XB11_SCHEMA
    assert row["input_sha256_lf"] == L.sha256_lf(f.read_bytes())


# ------------------------------------------------------------------------------------------ the shared hash-row rule
def _lane_text(d, text):
    """Write a lane's PRESPEC.md and a PRESPEC.sha256 that matches it, so stage (a) passes and the table is read."""
    T2._write(d / "PRESPEC.md", text)
    T2._write(d / "PRESPEC.sha256", L.file_sha256_lf(d / "PRESPEC.md") + "\n2026-12-18T00:00:00Z\n")


def test_code_table_refuses_odd_and_repeated_rows(tmp_path, frozen):
    """Fix round 4's shared hash-row rule, ported (round 2b part 4). A line that names one of the lane's code files
    and holds a 64-hex value but isn't the row the row pattern reads, a parsed row with a second hash, a nameless hash
    line in the table's block and a repeated row each make module_frozen refuse the table, naming the file and the
    line and never a hash or the line's text. Prose naming a file with no hash, another file's hash and a longer name
    still pass. C19's own G0c refuses an odd row too. Added in the fix round (G3 and G4): a table line with a hex run
    of 32 or more once spaces and marks are dropped (a 65-hex value, a hash split by a space) counts as a hash, and a
    name written with an HTML reference, a zero-width space, a full-width letter or a tag inside it still names the
    file."""
    lane, d = T2._lane(tmp_path, {"hook.py": "C19_TARGETS = []\n", "sib.py": "X = 1\n"})
    hook = {"rel": lane + "/hook.py", "path": d / "hook.py", "lane": lane, "binding": "assign"}
    good = (d / "PRESPEC.md").read_text(encoding="utf-8")
    assert good.splitlines()[7].startswith("| `%s/sib.py` |" % lane)            # line 8 is sib.py's row
    h, rel = L.file_sha256_lf(d / "sib.py"), lane + "/sib.py"
    # Each markup case but the first two sits in its own paragraph, so the name match alone must catch it.
    odd = {"| `./%s` | %s |\n" % (rel, h): "sib.py (line 9)",                  # a ./ path, in the table's block
           "|  | %s |\n" % h: "sib.py (line 9)",                                # a nameless hash row in the block
           "\n| **%s** | %s |\n" % (rel, h): "sib.py (line 10)",                # bold, no backticks
           "\n| `%s` | %s |\n" % (rel.replace("_", "\\_").replace(".py", "\\.py"), h): "sib.py (line 10)",
           "\n<tr><td>%s</td><td>%s</td></tr>\n" % (rel, h): "sib.py (line 10)",  # an HTML row
           "\n- `%s`: %s\n" % (rel, h): "sib.py (line 10)",                     # a list item
           "\nSIB.PY was frozen at %s.\n" % h: "sib.py (line 10)",              # prose, upper case
           "\n__sib.py__\n%s\n" % h: "sib.py (line 11)",                        # a name with its hash below it
           "| `%s` | %s |\n" % (rel, h + "0"): "sib.py (line 9)",              # G3: a 65-hex value under the row
           "| `%s` | %s %s |\n" % (rel, h[:32], h[32:]): "sib.py (line 9)",     # G3: a hash split by a space
           "| %s | %s |\n" % (rel, "-".join(h[i:i + 16] for i in range(0, 64, 16))): "sib.py (line 9)",
           "> | %s | %s |\n" % (rel, "0" * 32): "sib.py (line 9)",              # a 32-hex run in a quoted row
           "|  | %s |\n" % (h + "0"): "sib.py (line 9)",                        # a nameless 65-hex row in the block
           "\nsi&#98;.py %s\n" % h: "sib.py (line 10)",                         # G4: an HTML reference in the name
           "\nsib\u200b.py %s\n" % h: "sib.py (line 10)",                       # G4: a zero-width space
           "\n\uff53ib.py %s\n" % h: "sib.py (line 10)",                        # G4: a full-width letter
           "\nsi<b>b</b>.py %s\n" % h: "sib.py (line 10)"}                      # G4: a name split by a tag
    for extra, label in odd.items():
        _lane_text(d, good + extra)
        ok, m = HK.module_frozen(hook, tmp_path, T2._committed_as_is)
        assert not ok and len(m) == 1 and label in m[0] and "isn't a table row" in m[0], (extra, m)
        assert HK._HEX64.search(m[0]) is None and HK._LONG_HEX.search(m[0]) is None and extra.strip() not in m[0]
        assert HK.code_table(good + extra, lane, ["hook.py", "sib.py"])[2] == [label]
    for more in ("0" * 64, "0" * 65, "%s %s" % ("0" * 32, "0" * 32)):         # a parsed row with a second hash
        _lane_text(d, good.replace("| `%s` | %s |" % (rel, h), "| `%s` | %s | %s |" % (rel, h, more)))
        ok, m = HK.module_frozen(hook, tmp_path, T2._committed_as_is)
        assert not ok and "sib.py (line 8)" in m[0] and HK._HEX64.search(m[0]) is None, (len(more), m)
    _lane_text(d, good + "| `%s` | %s |\n" % (rel, h))
    ok, m = HK.module_frozen(hook, tmp_path, T2._committed_as_is)
    assert not ok and "sib.py (lines 8, 9) more than once" in m[0] and HK._HEX64.search(m[0]) is None, m
    for extra in ("\nsib.py is the hook's sibling.\n", "| `%s` | read at import |\n" % rel,
                  "\nAnother lane's other.py has LF SHA-256 %s.\n" % h, "\nmy_sib.py %s\n" % h,
                  "\nsib.pyc %s\n" % h, "| `%s` | %s |\n" % (rel, "0" * 31),
                  "| `%s` | commit abc1234, 2026-12-19T04:41:39Z |\n" % rel):
        _lane_text(d, good + extra)
        assert HK.module_frozen(hook, tmp_path, T2._committed_as_is) == (True, []), extra
    md = frozen[0]
    text = md.read_text(encoding="utf-8")
    row = [ln for ln in text.splitlines() if ln.startswith("| `%s/c19_run.py` |" % R.LANE_REL)][0]
    n = text.splitlines().index(row) + 2
    md.write_text(text.replace(row + "\n", row + "\n" + row.replace("| `", "| `./", 1) + "\n"), encoding="utf-8",
                  newline="\n")
    ok, det = R.g0c_code()
    assert not ok and "c19_run.py (line %d)" % n in det and HK._HEX64.search(det) is None, det


def test_every_scanned_lane_table_parses():
    """The hook's freeze check reads the owning lane's table (C18's, C20's and C22's have hooks today). Every lane
    folder the scan covers, and C19's own, has a table that parses under the shared rule with no repeat and no odd
    line: a frozen PRESPEC.md as it stands, a draft with its hash cells filled by 64 zeros where a freeze fills them.
    C16's frozen table holds three table lines that name a code file with no hash, and C22's draft records C18's
    hash on lines naming no C22 file. Both pass. Only design text is read, no run or results file."""
    lanes = sorted({lane for lane, _ in HK.lane_files()} | {R.LANE_REL})
    seen = []
    for lane in lanes:
        d = R.REPO / lane
        f = d / "PRESPEC.md" if (d / "PRESPEC.md").is_file() else d / "PRESPEC_DRAFT.md"
        if not f.is_file():
            continue
        text = re.sub(r"(?m)^(\|\s*`?%s/[A-Za-z0-9_]+\.py`?\s*\|\s*`?)FILL AT FREEZE" % re.escape(lane),
                      lambda m: m.group(1) + "0" * 64, f.read_text(encoding="utf-8"))
        table, twice, odd = HK.code_table(text, lane, HK.lane_code_names(R.REPO, lane))
        assert table and not twice and not odd, (lane, f.name, twice, odd)
        seen.append(lane.rsplit("/", 1)[1])
    for must in ("c16_detection_limits", "c18_sequential_baseline", "c20_metric_panel", "c22_usd0_fr4_fr6",
                 "c19_protocol_tests"):
        assert must in seen, (must, seen)
