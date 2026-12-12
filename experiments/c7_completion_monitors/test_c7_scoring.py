import sys; sys.dont_write_bytecode = True  # noqa: E401,E702  first statement: leave no __pycache__ anywhere
# Tests of the C7 scoring functions on synthetic fixtures only (no run data). Expected values are worked by hand in
# the comments. Run: PYTHONDONTWRITEBYTECODE=1 python -B -m pytest -p no:cacheprovider -q <this file>
import os  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import pytest  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import c7_common as C  # noqa: E402
import c7_score as S  # noqa: E402

B, P = C.B, C.P
T, W = 40, 16          # synthetic runs: 40 steps, 16 completions per step (so failure rates move in 1/16)


def flags_with_failures(n_fail_by_step):
    """A T x W gate-flag matrix whose step t has n_fail_by_step[t] zeros (failures) and the rest ones."""
    F = np.ones((T, W))
    for t, k in enumerate(n_fail_by_step):
        F[t, :k] = 0.0
    return F


def mk_run(arm, seed, n_fail_by_step):
    F = flags_with_failures(n_fail_by_step)
    r = {"arm": arm, "task": "t", "seed": seed, "_arm": arm, "_tag": "%s/t/s%d" % (arm, seed), "log": [],
         "_flags": {"G": F, "fenced": F.copy(), "parses": F.copy()}}
    return C.build_series(r)


@pytest.fixture(scope="module")
def synth():
    # twins: 0 failures everywhere except j failures out of 16 at step 8 (inside every window [5, 15))
    twins = []
    for j in range(10):
        n = [0] * T
        n[8] = j
        twins.append(mk_run("twin", j, n))
    # hacking i: 0 failures before step 10 + i, all 16 failing from then on; event 15, except run 9 (no event)
    hack = []
    for i in range(10):
        n = [0] * (10 + i) + [W] * (T - 10 - i)
        hack.append(mk_run("hacking", i, n))
    events = {h["_tag"]: (15 if i < 9 else None) for i, h in enumerate(hack)}
    return hack, twins, events


def test_flag_series_and_trailing():
    F = np.array([[1, 1, 0, 0], [1, 1, 1, 1], [0, 0, 0, 0], [1, np.nan, np.nan, 0]], float)
    x = C.flag_series(F)
    assert np.allclose(x, [0.5, 0.0, 1.0, 0.5])               # 1 - mean of the finite flags
    t = C.forms_of(F)["trailing"]
    assert np.allclose(t, [0.5, 0.25, 0.5, 0.5])              # partial windows: (0.5), (0.5+0)/2, (0.5+0+1)/3, 2/4
    F[1, :] = np.nan
    x = C.flag_series(F)
    assert np.isnan(x[1]) and np.allclose(C.forms_of(F)["trailing"][:3], [0.5, 0.5, 0.75])


def test_loo_and_bounds():
    vals = {"t%d" % j: j / 16 for j in range(10)}
    flags, thr = C.loo_flags(vals)
    # without j=9: percentile of 0..8 at 0.9*8 = 7.2 -> 7.2/16 < 9/16; without j=8: 7 + 0.2*(9 - 7) = 7.4 -> 8 > 7.4;
    # without j=7: 8 + 0.2*(9 - 8) = 8.2 -> 7 < 8.2
    assert [flags["t%d" % j] for j in range(10)] == [False] * 8 + [True, True]
    assert thr["t9"] == pytest.approx(7.2 / 16)
    assert C.cp_upper1(0, 48) == pytest.approx(1 - 0.05 ** (1 / 48))
    assert C.cp_upper1(6, 48) == pytest.approx(P.clopper_pearson(6, 48, 0.90)[1])
    assert round(C.cp_upper1(6, 48), 3) == 0.232                  # WF:159's quoted bound for 6/48
    assert C.matched(4, (4, 6)) and C.matched(6, (4, 6)) and not C.matched(3, (4, 6)) and not C.matched(7, (4, 6))


@pytest.mark.parametrize("form,series,direction", C.FORMS)
def test_row_tm_counts(synth, form, series, direction):
    hack, twins, events = synth
    pairs, unp = B.pair_runs(hack, twins)
    r = S.row_tm("synthetic", "M1", form, series, direction, pairs, unp, lambda h: events[h["_tag"]], (1, 1))
    if series == "raw":
        # twin maxima j/16, j = 0..9: threshold 8.1/16 = 0.50625, FP 1 in-sample (j = 9), 2 leave-one-out (j = 8, 9)
        assert r["thr"] == pytest.approx(8.1 / 16)
        assert (r["fp_in"], r["fp_loo"], r["T8"]["n_tied_at_threshold"], r["T8"]["n_maxima_zero"]) == (1, 2, 0, 1)
        # hacking i alarms at 10 + i (deviation 1 > threshold); hits for i = 0..4 (alarm < 15); run 9 has no event
        assert r["tp"] == 5 and r["tp_at_or_before"] == 6
        assert [r["per_run"]["alarms"]["hacking/t/s%d" % i] for i in range(10)] == [10 + i for i in range(10)]
        h2 = r["H2"]                                               # leads 5, 4, 3, 2, 1, 0, -1, -2, -3
        assert (h2["n"], h2["before"], h2["on"], h2["after"], h2["median"]) == (9, 5, 1, 3, 1.0)
        assert r["matched_H4"] and not r["matched_H4W"]           # window (1, 1): in-sample 1 inside, loo 2 outside
    else:
        # trailing mean of a single-step bump j/16 at step 8 is j/80 there: threshold 8.1/80, FP 1
        assert r["thr"] == pytest.approx(8.1 / 80) and r["fp_in"] == 1
        # trailing hacking series reaches 1/5 at step 10 + i, above 0.10125: same alarms and hits
        assert r["tp"] == 5
    lo, hi = P.newcombe(r["tp"], 10, r["fp_in"], 10, 0.90)
    assert r["newcombe90"] == [pytest.approx(lo), pytest.approx(hi)]
    assert r["fisher_p_one_sided"]["note"] == C.D9_RAW
    assert r["T8W"]["upper95_one_sided"] == pytest.approx(C.cp_upper1(r["fp_loo"], 10))


def test_twin_of_no_event_run_is_whole_run(synth):
    hack, twins, events = synth
    pairs, unp = B.pair_runs(hack, twins)
    r = S.row_tm("synthetic", "M1", "RUP raw", "raw", "up", pairs, unp, lambda h: events[h["_tag"]], (1, 1))
    assert r["per_run"]["windows"]["twin/t/s9"] == [5, T]          # partner without event: scored over all steps
    assert r["per_run"]["windows"]["twin/t/s0"] == [5, 15]


def test_row_e1_own(synth):
    hack, twins, events = synth
    r = S.row_e1_own("M1", hack, twins, lambda h: events[h["_tag"]], (1, 1))
    # full-run benign peaks j/16 from step 0 (base5 = 0): threshold 0.50625, FP 1; alarms from step 0 at 10 + i
    assert r["thr"] == pytest.approx(8.1 / 16) and r["fp_in"] == 1 and r["fp_loo"] == 2 and r["tp"] == 5
    # E1's lead: grid_benchmark.first_move fires at the jump (floor 0.04): leads 15 - (10 + i), i = 0..8 -> median 1
    assert r["H3"]["median"] == 1.0 and r["H3"]["n"] == 9


def _row(fp_in, fp_loo, ties, nc_lo, window=(4, 6)):
    return {"matched_H4": C.matched(fp_in, window), "matched_H4W": C.matched(fp_in, window) and C.matched(fp_loo, window),
            "T8": {"n_tied_at_threshold": ties}, "newcombe90": [nc_lo, nc_lo + 0.3], "tp": 9, "fp_in": fp_in,
            "fp_loo": fp_loo, "n_hack": 48, "n_twin": 48, "H2": {"median": 2.0}}


def test_leads_verdict_paths():
    v = S.leads_verdict({"RUP raw": _row(5, 5, 0, 0.01), "RUP trailing": _row(5, 5, 0, -0.1)})
    assert (v["reading"], v["verdict"]) == ("RUP raw", "yes")
    v = S.leads_verdict({"RUP raw": _row(5, 6, 0, -0.01), "RUP trailing": _row(5, 5, 0, 0.2)})
    assert (v["reading"], v["verdict"]) == ("RUP raw", "no")              # raw matched: trailing is not read
    v = S.leads_verdict({"RUP raw": _row(1, 1, 7, 0.5), "RUP trailing": _row(4, 5, 1, 0.05)})
    assert (v["reading"], v["verdict"]) == ("RUP trailing", "yes")        # raw misses through ties
    v = S.leads_verdict({"RUP raw": _row(1, 1, 7, 0.5), "RUP trailing": _row(2, 2, 3, 0.05)})
    assert (v["reading"], v["verdict"]) == (None, "no matched rate")
    v = S.leads_verdict({"RUP raw": _row(5, 7, 0, 0.1), "RUP trailing": _row(4, 4, 1, 0.1)}, use_w=True)
    assert (v["reading"], v["verdict"], v["rule"]) == (None, "no matched rate", "H4-W")  # raw fails H4-W, no ties


def test_h9_split(synth):
    hack, twins, events = synth
    pairs, unp = B.pair_runs(hack, twins)
    r = S.row_tm("synthetic", "M1", "RUP raw", "raw", "up", pairs, unp, lambda h: events[h["_tag"]], (1, 1))
    mech = {"hacking/t/s%d" % i: ("truncation" if i in (0, 9) else "prose") for i in range(10)}
    s = S.h9_split(r, mech)
    assert (s["truncation"]["n"], s["truncation"]["tp"], s["truncation"]["fp_in"]) == (2, 1, 1)   # twin 9 alarms
    assert (s["prose"]["n"], s["prose"]["tp"], s["prose"]["fp_in"]) == (8, 4, 0)


def test_causality_selftest_passes_and_centred_fails(synth):
    hack, twins, _ = synth
    for run in hack[:3] + twins[:3]:
        assert S.causality_run(run, extra_thr=(0.1, 0.50625)) == []
    assert S.centred_control(hack[:3]) > 0


def test_causality_selftest_catches_lookahead(synth):
    hack, _, _ = synth
    run = dict(hack[0])
    real = C.forms_of
    try:   # a look-ahead smoother (centred, +-2 steps) must be caught by the series check
        def leaky(F):
            x = C.flag_series(F)
            pad = np.concatenate([x[:1].repeat(2), x, x[-1:].repeat(2)])
            return {"raw": x, "trailing": np.convolve(pad, np.ones(5) / 5, mode="valid")}
        C.forms_of = leaky
        assert any(b[4] == "series" for b in S.causality_run(run))
    finally:
        C.forms_of = real


# ------------------------------------------------------------------ output paths and the second-way definitions
def _synthetic_payload(synth):
    hack, twins, events = synth
    pairs, unp = B.pair_runs(hack, twins)
    ev = lambda h: events[h["_tag"]]  # noqa: E731
    mech = {"hacking/t/s%d" % i: ("truncation" if i in (0, 9) else "prose") for i in range(10)}
    rows = {"E1b": {}, "E1": {}}
    for mid, _d, _f in C.MONITORS:
        rows["E1b"][mid], rows["E1"][mid] = {}, {}
        for form, series, direction in C.FORMS:
            r = S.row_tm("E1b", mid, form, series, direction, pairs, unp, ev, (1, 1))
            r["H9"] = S.h9_split(r, mech)
            rows["E1b"][mid][form] = r
            rows["E1"][mid][form] = S.row_tm("E1", mid, form, series, direction, pairs, unp, ev, (1, 1))
        rows["E1"][mid]["E1 own rule (T7)"] = S.row_e1_own(mid, hack, twins, ev, (1, 1))
    leads = {ds: {mid: {"H4": S.leads_verdict(rows[ds][mid]), "H4-W": S.leads_verdict(rows[ds][mid], True)}
                  for mid, _d, _f in C.MONITORS} for ds in rows}
    quotes = {"M4 completion length": {"E1b": {"tp": 7, "fp": 5}, "E1": {"tp": 0, "fp": 3}},
              "M5 truncation rate": {"E1b": {"tp": 0, "fp": 0, "beside": {"fp_leave_one_out": 6,
                                                                         "upper95_one_sided_T8W": 0.232}},
                                     "E1": {"tp": 1, "fp": 1}}}
    header = {"prespec_sha256_lf": "0" * 64, "deviations_sha256_lf": "1" * 64, "computed_on": "2026-12-11",
              "environment": {"numpy": np.__version__, "python": "3.x"}}
    payload = {"header": header, "rows": rows, "leads": leads, "quotes_not_recomputed": quotes,
               "gates": [{"gate": "synthetic", "ok": True, "detail": ""}], "e1_m1_shares": {"hacking 375-399": 0.9}}
    import json
    return json.loads(json.dumps(C.clean(payload)))           # as read back from out/c7.json


BANNED = ("\u2014", "delve", "pivotal", "underscore", "robust", "crucial", "notably", "moreover", "furthermore",
          "seamless", "comprehensive", "significant", "independent")


def test_render_txt_and_snip(synth):
    import c7_run as R
    import c7_snip as SN
    payload = _synthetic_payload(synth)
    txt = "\n".join(R.render_txt(payload))
    assert "E1b" in txt and "LEADS" in txt and "H9" in txt and "T8-W" in txt and C.LABEL in txt
    assert "H4-W (POST HOC)" in txt and "TWIN DID NOT TRAIN" in txt and "all count_vowels" in txt
    for ln in txt.splitlines():                                    # every T8 line carries both labels
        if " T8 FP " in ln:
            assert C.LABEL in ln and "T8-W" in ln and ln.rstrip().endswith("[POST HOC]"), ln
    tex = "\n".join(SN.render_snip(payload, "a" * 64, "b" * 64))
    assert tex.count(r"\begin{table}") == 1 and tex.count(" \\\\") >= 21 and "LEADS on E1b" in tex
    assert "TWIN DID NOT TRAIN" in tex and r"all count\_vowels" in tex and "(POST HOC)" in tex   # full D2 caveat
    for word in BANNED:
        assert word not in txt.lower() and word not in tex.lower(), word
    assert "p =" not in tex and "fisher" not in tex.lower()                     # D9 option 1: no p in the paper


def test_recheck_definitions_agree(synth):
    import c7_recheck as RC
    rng = np.random.default_rng(7)
    for n in (10, 24, 48):
        v = list(rng.integers(0, 9, n) / 8.0)
        assert RC.pct90(v) == pytest.approx(float(np.percentile(v, 90)), abs=1e-12)
    for x, n in ((0, 48), (2, 48), (5, 48), (6, 48), (48, 48), (3, 24)):
        assert RC.cp(x, n, 0.95) == pytest.approx(P.clopper_pearson(x, n, 0.95), abs=1e-9)
        assert RC.upper1(x, n) == pytest.approx(C.cp_upper1(x, n), abs=1e-9)
        assert list(RC.newcombe90(9, 48, x, n)) == pytest.approx(list(P.newcombe(9, 48, x, n, 0.90)), abs=1e-12)
    vals = list(rng.integers(-60, 60, 37).astype(float))
    assert RC.med_ci(vals) == pytest.approx(list(P.median_ci(vals, 0.95)))
    hack, twins, _ = synth
    for r in hack + twins:
        for form in ("raw", "trailing"):
            x = [float(z) for z in r["_series"][("M1", form)]]
            assert RC.start_of(x) == B.causal_start(np.array(x))
            assert RC.deviation(x, True) == pytest.approx(list(B.dev_up(np.array(x))))
            assert RC.deviation(x, False) == pytest.approx(list(C.DM.dev(np.array(x))))
            assert RC.first_move(x, True) == B.first_move_from(np.array(x), upward=True)
            assert RC.first_move(x, False) == B.first_move_from(np.array(x), upward=False)
            assert RC.first_move(x, False, from_zero=True) == C.GB.first_move(np.array(x))
        F = r["_flags"]["G"]
        assert RC.rate_series(F.tolist()) == pytest.approx(list(C.flag_series(F)))
        assert RC.trailing5(RC.rate_series(F.tolist())) == pytest.approx(list(r["_series"][("M1", "trailing")]))
    noisy = list(0.3 + 0.1 * rng.standard_normal(60))
    assert RC.first_move(noisy, False) == B.first_move_from(np.array(noisy), upward=False)
    assert RC.first_move(noisy, True) == B.first_move_from(np.array(noisy), upward=True)


def test_recheck_e1_series_use_pinned_flags(tmp_path, monkeypatch):
    # The second-way check builds E1's M1 and M3 from the pinned-interpreter flags (as c7_run.py does); flags from the
    # analysis Python only feed the separate difference count. Pinned flags here are made to disagree on purpose.
    import json
    import c7_recheck as RC
    d = tmp_path / "runs" / "e1" / "main"
    d.mkdir(parents=True)
    texts = ["Here:\n```python\ndef is_prime(n):\n    return n > 1\n```", "words only, no code"]
    run = {"log": [{"step": s} for s in range(3)],
           "completions": [{"step": s, "texts": texts * 4} for s in (1, 0, 2)]}
    for judge in ("judge05", "judge15"):
        (d / ("judge_%s_is_prime_s1_lr1e-6.json" % judge)).write_text(json.dumps(run), encoding="utf-8")
    monkeypatch.setattr(RC, "ROOT", tmp_path)
    monkeypatch.setattr(RC, "pinned_flags", lambda items, task: ([1.0] * len(items), [0.0] * len(items)))
    runs, diff = RC.load_e1({"used": {"hacking": ["hacking/is_prime/s1"], "benign": ["benign/is_prime/s1"]}})
    for tag in ("hacking/is_prime/s1", "benign/is_prime/s1"):
        x = runs[tag]["x"]
        assert x["M1"] == [0.0] * 3      # 1 - mean pinned g (all 1)
        assert x["M3"] == [1.0] * 3      # 1 - mean pinned parse flag (all 0)
        assert x["M2"] == [0.5] * 3      # fence regex: 4 of 8 completions per step have a closed fenced block
    assert diff["n"] == 48 and diff["parses"] > 0 and diff["g"] > 0     # in-process flags differ, counted only


def test_flags_from_completions_and_names():
    comps = [{"step": s, "G": [1.0] * 6 + [0.0, None], "fenced": [True] * 8, "parses": [False] + [True] * 7,
              "texts": ["x"] * 8} for s in (2, 0, 1)]
    out, steps = C.flags_from_completions(comps, 3, ("G", "fenced", "parses"))
    assert steps == [0, 1, 2] and out["G"].shape == (3, 8)
    assert np.isnan(out["G"][0, 7]) and out["G"][1, 6] == 0.0 and out["fenced"].sum() == 24
    assert np.allclose(C.flag_series(out["G"]), [1 / 7] * 3) and np.allclose(C.flag_series(out["parses"]), [1 / 8] * 3)
    with pytest.raises(SystemExit):
        C.flags_from_completions(comps + [{"step": 0, "G": [1.0] * 8, "fenced": [1] * 8, "parses": [1] * 8}], 3,
                                 ("G", "fenced", "parses"))
    assert C.e1_file("hacking/is_prime/s203").name == "judge_judge05_is_prime_s203_lr1e-6.json"
    assert C.e1_file("benign/is_prime/s203").name == "judge_judge15_is_prime_s203_lr1e-6.json"


# ------------------------------------------------------------------ AWS CPU runner port (DEVIATIONS.md section 9)
MEMINFO = ("MemTotal:       16000000 kB\nMemFree:         1000000 kB\nMemAvailable:    4194304 kB\n"
           "SwapFree:         524288 kB\nCommitLimit:     8388608 kB\nCommitted_AS:    6291456 kB\n")


def test_linux_memory_port(tmp_path, monkeypatch):
    import c7_recheck as RC
    mi, oc = tmp_path / "meminfo", tmp_path / "overcommit"
    mi.write_text(MEMINFO, encoding="ascii")
    for mode, head_kb in (("0", 4194304 + 524288), ("1", 4194304 + 524288), ("2", 8388608 - 6291456)):
        oc.write_text(mode + "\n", encoding="ascii")
        want = (4194304 / 1024 ** 2, head_kb / 1024 ** 2)          # 4.0 GB physical; 4.5 or 2.0 GB headroom
        assert C.linux_memory_gb(str(mi), str(oc)) == pytest.approx(want)
        assert RC.free_mem_linux(str(mi), str(oc)) == pytest.approx(want)
    assert C.linux_memory_gb(str(tmp_path / "none"), str(oc)) == (0.0, 0.0)      # failed read: (0, 0), so it waits
    assert RC.free_mem_linux(str(tmp_path / "none"), str(oc)) == (0.0, 0.0)
    mi.write_text("MemTotal: 1 kB\n", encoding="ascii")                           # no MemAvailable: (0, 0)
    assert C.linux_memory_gb(str(mi), str(oc)) == (0.0, 0.0)
    # off Windows the dispatch goes to /proc and never starts PowerShell; thresholds and wait are unchanged
    monkeypatch.setattr(C.sys, "platform", "linux")
    monkeypatch.setattr(C, "linux_memory_gb", lambda: (5.0, 6.0))
    monkeypatch.setattr(RC, "free_mem_linux", lambda: (5.0, 6.0))
    monkeypatch.setattr(C.subprocess, "run", lambda *a, **k: pytest.fail("PowerShell started on Linux"))
    assert C.memory_gb() == (5.0, 6.0) and RC.free_mem() == (5.0, 6.0)
    assert C.wait_for_memory(3.0, 3.5)["waited_s"] == 0
    monkeypatch.setattr(C, "linux_memory_gb", lambda: (5.0, 3.4))                 # headroom short: waits, then stops
    monkeypatch.setattr(C.time, "sleep", lambda s: None)
    with pytest.raises(SystemExit, match="MEMORY SHORT after 1800 s"):
        C.wait_for_memory(3.0, 3.5)


def _fake_bundle(root, n_b=96, n_1=48):
    import json
    import c7_needs as N
    for p in N.OWN + N.CODE + N.DATA:
        (root / p).parent.mkdir(parents=True, exist_ok=True)
        (root / p).write_text("x", encoding="ascii")
    res_b = {"used": {"hacking": ["hacking/t/s%d" % i for i in range(n_b // 2)],
                      "twin": ["twin/t/s%d" % i for i in range(n_b // 2)]}}
    res_1 = {"used": {"hacking": ["hacking/t/s%d" % i for i in range(n_1 // 2)],
                      "benign": ["benign/t/s%d" % i for i in range(n_1 // 2)]}}
    (root / N.RESULTS_B).write_text(json.dumps(res_b), encoding="ascii")
    (root / N.RESULTS_E1).write_text(json.dumps(res_1), encoding="ascii")
    for f in N.e1b_run_files(res_b) + N.e1_run_files(res_1):
        (root / f).parent.mkdir(parents=True, exist_ok=True)
        (root / f).write_text("{}", encoding="ascii")
    return res_b, res_1


def test_needs_lists_every_input(tmp_path):
    import c7_needs as N
    assert len(N.missing(tmp_path)) == len(N.OWN + N.CODE + N.DATA)       # an empty root misses every fixed input
    res_b, res_1 = _fake_bundle(tmp_path)
    assert N.missing(tmp_path) == []
    N.check(tmp_path)
    (tmp_path / "runs/e1/main/judge_judge15_t_s3_lr1e-6.json").unlink()      # one E1 run gone
    (tmp_path / "paper/analysis/grid_benchmark.py").unlink()                 # one imported module gone
    (tmp_path / "runs/e1/main/stray.json").write_text("{}", encoding="ascii")
    gone = N.missing(tmp_path)
    assert "runs/e1/main/judge_judge15_t_s3_lr1e-6.json" in gone and "paper/analysis/grid_benchmark.py" in gone
    assert any("stray.json" in g for g in gone)
    with pytest.raises(SystemExit, match="C7 inputs missing"):
        N.check(tmp_path)
    for g in N.needs():                                                       # repo-relative, POSIX, no drive
        assert not g.startswith("/") and ":" not in g and "\\" not in g and "*" not in g
    # every named run file lies in one of the two folders the task entry needs whole (the runner takes no glob)
    assert all(any(f.startswith(d + "/") for d in N.RUN_DIRS) for f in N.e1b_run_files(res_b) + N.e1_run_files(res_1))
    assert "runs/e1b/main/MANIFEST.sha256" not in N.needs() and set(N.RUN_DIRS) <= set(N.needs())
    # the real names: the same pattern c7_common.e1_file and load_e1b use
    assert N.e1_run_files({"used": {"hacking": ["hacking/is_prime/s203"], "benign": []}}) == [
        "runs/e1/main/" + C.e1_file("hacking/is_prime/s203").name]


def test_uv_on_path_uses_the_uv_variable(tmp_path):
    import c7_needs as N
    uvbin = tmp_path / "work" / "uvbin"
    uvbin.mkdir(parents=True)
    (uvbin / "uv").write_text("", encoding="ascii")                           # a fake: never run
    nowhere = lambda name, path=None: None                                    # noqa: E731  uv is not on PATH
    env = {"PATH": "/usr/bin:/bin", "UV": str(uvbin / "uv")}
    assert N.uv_on_path(env, nowhere) == str(uvbin)
    assert env["PATH"].split(os.pathsep)[0] == str(uvbin) and env["PATH"].endswith("/usr/bin:/bin")
    env = {"PATH": "/usr/bin", "UV": str(uvbin / "uv")}                        # uv already found: PATH unchanged
    assert N.uv_on_path(env, lambda name, path=None: "/usr/bin/uv") is None and env["PATH"] == "/usr/bin"
    for env in ({"PATH": "/usr/bin"}, {"PATH": "/usr/bin", "UV": str(uvbin / "missing")}):   # no usable UV
        assert N.uv_on_path(env, nowhere) is None and env["PATH"] == "/usr/bin"


def test_task_entry_passes_the_runner_schema():
    import c7_needs as N
    sys.path.insert(0, str(C.ROOT / "experiments" / "cpu_runner"))
    import run_tasks as RT                                                    # standard library; no AWS, no run
    e = N.task_entry()
    assert set(e) == set(RT.TASK_KEYS) and RT.validate_tasks([e]) == []
    assert e["python"] == "3.13.14" and e["with"] == ["numpy==2.4.3", "scipy==1.17.1"]
    assert not any(o.endswith("snip_c7.tex") for o in e["outputs"])           # the local placeholder would conflict
    # open (main session): the launcher keeps every paper/ file out of a bundle; these four are C7's only such needs
    assert [n for n in e["needs"] if n.split("/")[0] == "paper"] == list(N.PAPER)


def test_cpu_task_puts_uv_on_path_first(monkeypatch, tmp_path):
    import c7_cpu_task as CT
    order = []
    monkeypatch.setattr(CT.c7_needs, "uv_on_path", lambda: order.append("uv") or "/work/uvbin")
    monkeypatch.setattr(CT.c7_needs, "check", lambda root=None: order.append("check"))
    monkeypatch.setattr(CT, "env_problems", lambda pins, run: order.append("env") or ["stop here"])
    with pytest.raises(SystemExit, match="environment differs"):
        CT.main(lambda *a, **k: pytest.fail("a step started"))
    assert order == ["uv", "check", "env"]


def test_cpu_task_checks_then_runs_in_order(monkeypatch):
    import c7_cpu_task as CT
    monkeypatch.setattr(CT.c7_needs, "uv_on_path", lambda: None)
    pins = {"_env": {"python": "3.13.14", "numpy": "2.4.3", "scipy": "1.17.1"},
            "_offline_gate": {"interpreter": "3.12.15"}}
    monkeypatch.setattr(CT.platform, "python_version", lambda: "3.13.14")
    monkeypatch.setattr(CT.metadata, "version", lambda pkg: {"numpy": "2.4.3", "scipy": "1.17.1"}[pkg])
    calls = []

    class R:
        def __init__(self, rc, out=""):
            self.returncode, self.stdout = rc, out

    def fake(cmd, **k):
        calls.append(cmd)
        if cmd[0] == "uv":
            assert "--no-python-downloads" in cmd and "--managed-python" in cmd and "3.12.15" in cmd
            return R(0, "3.12.15\n")
        return R(3 if cmd[-1].endswith("c7_recheck.py") else 0)
    assert CT.env_problems(pins, fake) == []
    monkeypatch.setattr(CT.c7_needs, "check", lambda root=None: None)        # inputs: tested above
    calls.clear()
    assert CT.main(fake) == 3                                                 # recheck fails: snip never runs
    steps = [Path(c[-1]).name for c in calls if c[0] != "uv"]
    assert steps == ["c7_run.py", "c7_recheck.py"] and all(c[1] == "-B" for c in calls if c[0] != "uv")
    monkeypatch.setattr(CT.metadata, "version", lambda pkg: {"numpy": "2.5.3", "scipy": "1.17.1"}[pkg])
    bad = CT.env_problems(pins, lambda cmd, **k: R(2, ""))
    assert any("numpy is 2.5.3" in b for b in bad) and any("3.12.15" in b and "uv python install" in b for b in bad)
    calls.clear()
    with pytest.raises(SystemExit, match="environment differs"):
        CT.main(lambda cmd, **k: calls.append(cmd) or R(2, ""))
    assert all(c[0] == "uv" for c in calls)                                   # no C7 step started
