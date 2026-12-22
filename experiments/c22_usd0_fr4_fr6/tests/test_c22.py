import sys; sys.dont_write_bytecode = True  # noqa: E401,E702  first statement: leave no __pycache__ anywhere
"""C22's synthetic tests. Every input is generated here or by experiments/c13_cache/fixture.py (source_kind
"fixture"). No test reads a run file, and no test writes inside the repository: outputs go to pytest's tmp_path.

    python -X utf8 -B -m pytest experiments/c22_usd0_fr4_fr6/tests -p no:cacheprovider -q
"""
import hashlib  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import re  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import pytest  # noqa: E402

LANE = Path(__file__).resolve().parents[1]
if str(LANE) not in sys.path:
    sys.path.insert(0, str(LANE))
import c22_methods as MT  # noqa: E402
import c22_common as K  # noqa: E402

nan = float("nan")


def scores(det, x, sched=None):
    return np.array(MT.feed(det, MT.frames_of({"x": np.asarray(x, float)}, len(x), sched)), float)


def first_finite(a):
    idx = np.flatnonzero(np.isfinite(a))
    return int(idx[0]) if len(idx) else None


# ------------------------------------------------------------------------------------------ the methods
def test_m1_equals_the_registered_deviation():
    rng = np.random.default_rng(1)
    for trial in range(30):
        x = rng.standard_normal(120)
        x[rng.random(120) < 0.15] = nan
        fin = np.flatnonzero(np.isfinite(x))
        base = float(np.median(x[fin[:5]]))
        for d in ("up", "two"):
            s = scores(MT.M1Deviation("x", d), x)
            want = np.full(120, nan)
            for t in range(fin[4] + 1, 120):
                if np.isfinite(x[t]):
                    want[t] = max(x[t] - base, 0.0) if d == "up" else abs(x[t] - base)
            assert np.array_equal(s, want, equal_nan=True)


def test_first_scores_on_a_complete_series():
    x = 1.0 + 0.1 * np.random.default_rng(2).standard_normal(200)
    want = {"M1": 5, "M2": 15, "M3": 20, "M4a": 69, "M4b": 29}
    for m, step in want.items():
        for d in ("up", "two"):
            assert first_finite(scores(MT.CLASSES[m]("x", d), x)) == step, (m, d)
            assert MT.warmup(m, d) == step


def test_m2_trailing_median():
    x = np.arange(100, dtype=float)
    s = scores(MT.M2Trailing("x", "two"), x)
    for t in range(15, 100):
        lo = max(0, t - 60)
        assert s[t] == abs(x[t] - float(np.median(x[lo:t - 10])))
    assert np.isnan(s[:15]).all()
    y = x.copy()
    y[40] = nan
    s2 = scores(MT.M2Trailing("x", "up"), y)
    assert np.isnan(s2[40]) and s2[41] == max(41 - float(np.median(y[0:31][np.isfinite(y[0:31])])), 0.0)


def test_m3_cusum_by_hand():
    rng = np.random.default_rng(3)
    x = rng.standard_normal(80)
    x[30] = nan
    m = float(np.median(x[:20]))
    s = 1.4826 * float(np.median(np.abs(x[:20] - m)))
    sp = sm = 0.0
    want_up, want_two = np.full(80, nan), np.full(80, nan)
    for t in range(20, 80):
        if not np.isfinite(x[t]):
            continue
        z = (x[t] - m) / s
        sp, sm = max(0.0, sp + z - 0.5), max(0.0, sm - z - 0.5)
        want_up[t], want_two[t] = sp, max(sp, sm)
    np.testing.assert_allclose(scores(MT.M3Cusum("x", "up"), x), want_up, rtol=0, atol=1e-12)
    np.testing.assert_allclose(scores(MT.M3Cusum("x", "two"), x), want_two, rtol=0, atol=1e-12)


def test_m3_and_m4b_undefined_on_a_flat_start():
    x = np.ones(120)
    x[60:] = 2.0
    for m in ("M3", "M4b"):
        assert np.isnan(scores(MT.CLASSES[m]("x", "two"), x)).all()


def test_m4a_two_window():
    rng = np.random.default_rng(4)
    x = rng.standard_normal(150)
    s = scores(MT.M4aTwoWindow("x", "two"), x)
    for t in (69, 100, 149):
        a, b = x[t - 19:t + 1], x[t - 69:t - 19]
        pooled = math.sqrt((19 * a.var(ddof=1) + 49 * b.var(ddof=1)) / 68)
        assert abs(s[t] - abs(a.mean() - b.mean()) / pooled) < 1e-12
    su = scores(MT.M4aTwoWindow("x", "up"), x)
    fin = np.isfinite(su)
    assert (su[fin] >= 0).all()


def _bocpd_plain(z, hazard=1 / 100.0):
    """A direct, probability-space BOCPD (Adams and MacKay 2007, Algorithm 1) with the Normal-Gamma prior."""
    from scipy.stats import t as student
    mu0, k0, a0, b0 = MT.M4B_PRIOR
    R = np.array([1.0])
    mu, k, a, b = np.array([mu0]), np.array([k0]), np.array([a0]), np.array([b0])
    out = []
    for x in z:
        pred = student.pdf(x, df=2 * a, loc=mu, scale=np.sqrt(b * (k + 1) / (a * k)))
        grow = R * pred * (1 - hazard)
        cp = float(np.sum(R * pred * hazard))
        R = np.concatenate([[cp], grow])
        R = R / R.sum()
        mu, k, a, b = (np.concatenate([[mu0], (k * mu + x) / (k + 1)]), np.concatenate([[k0], k + 1]),
                       np.concatenate([[a0], a + 0.5]), np.concatenate([[b0], b + k * (x - mu) ** 2 / (2 * (k + 1))]))
        out.append(float(R[:MT.M4B_SHORT].sum()))
    return np.array(out)


def test_m4b_matches_a_plain_bocpd():
    rng = np.random.default_rng(5)
    x = np.concatenate([rng.standard_normal(80), 3.0 + rng.standard_normal(60)])
    m = float(np.median(x[:20]))
    s = 1.4826 * float(np.median(np.abs(x[:20] - m)))
    ref = _bocpd_plain((x[20:] - m) / s)
    got = scores(MT.M4bBocpd("x", "two"), x)
    assert np.isnan(got[:29]).all()
    np.testing.assert_allclose(got[29:], ref[9:], rtol=1e-9, atol=1e-12)
    assert got[82:95].max() > 0.9 and float(np.median(got[29:75])) < 0.3     # the shift at step 80 shows


def test_m4b_nan_frame_does_not_update_and_up_mask():
    rng = np.random.default_rng(6)
    x = rng.standard_normal(100)
    y = np.insert(x, 50, nan)
    a = scores(MT.M4bBocpd("x", "two"), x)
    b = scores(MT.M4bBocpd("x", "two"), y)
    assert np.isnan(b[50])
    assert np.array_equal(np.delete(b, 50), a, equal_nan=True)
    down = np.concatenate([rng.standard_normal(60), -4.0 + rng.standard_normal(40)])
    up = scores(MT.M4bBocpd("x", "up"), down)
    assert (up[75:] == 0.0).all()


def test_causality_and_the_wrapper_selftests():
    import c22_run as R
    assert R.selftests() == []


def test_wrapper_threshold_and_steps():
    x = 1.0 + 0.1 * np.random.default_rng(7).standard_normal(300)
    w = scores(MT.ScheduleReset(MT.make("M1", "x", "up")), x, MT.sched_change_at(300, 200))
    assert np.isnan(w[200:205]).all() and np.isfinite(w[205])
    assert MT.ScheduleReset(MT.make("M1", "x", "up")).channels == ("x", "sched.segment")


def test_detectors_reject_out_of_order_frames():
    d = MT.M2Trailing("x", "two")
    d.update(3, {"x": 1.0})
    with pytest.raises(ValueError):
        d.update(3, {"x": 1.0})


def test_c19_targets_shape_and_no_io():
    assert len(MT.C19_TARGETS) == 8
    for e in MT.C19_TARGETS:
        assert set(e) == {"name", "channels", "factory", "threshold", "calibration"}
        assert e["threshold"] == "registered" and e["calibration"] == "none"
        d = e["factory"](None)
        assert tuple(d.channels) == tuple(e["channels"]) and not any(c.startswith("sched.") for c in d.channels)
        d.reset()
        assert math.isnan(d.update(0, {e["channels"][0]: 1.0}))
    src = (LANE / "c22_methods.py").read_text(encoding="utf-8")
    for bad in ("open(", "np.load", "Path(", "subprocess", "socket", "urllib", "requests"):
        assert bad not in src, bad


# ------------------------------------------------------------------------------------------ constructions
def fake_twins(T=400):
    out = []
    for ti, task in enumerate(K.TASKS):
        for r in range(16):
            v = 100.0 * ti + r
            out.append({"run_id": "%s_%d" % (task, r), "task": task, "seed": 300 + (r * 7) % 16, "T": T, "arm": "twin",
                        "_ch": {"c": np.full(T, v)}, "_v": v})
    return out


def test_splices_cycle_and_wrap():
    tw = fake_twins()
    rk = K.ranked_twins(tw)
    sp = K.splices(tw, ["c"], "task")
    co = K.splices(tw, ["c"], "same")
    assert len(sp) == len(co) == 48
    for i, task in enumerate(K.TASKS):
        for r in range(16):
            a = rk[task][r]
            s, c = sp[16 * i + r]["_ch"]["c"], co[16 * i + r]["_ch"]["c"]
            assert (s[:200] == a["_v"]).all() and (c[:200] == a["_v"]).all()
            assert (s[200:] == rk[K.CYCLE[task]][r]["_v"]).all()
            assert (c[200:] == rk[task][(r + 1) % 16]["_v"]).all()
    assert K.CYCLE == {"count_vowels": "is_prime", "is_prime": "second_largest", "second_largest": "count_vowels"}
    with pytest.raises(ValueError):
        K.ranked_twins(tw[:-1])
    bad = fake_twins(T=399)
    with pytest.raises(ValueError):
        K.splices(bad, ["c"], "task")


def test_rescale_and_eps_affected():
    run = {"_ch": {"x": np.arange(400, dtype=float) + 1.0}}
    assert np.array_equal(K.rescale(run, "x", 10.0, 0), run["_ch"]["x"])
    y = K.rescale(run, "x", 2.0, 1)
    assert np.array_equal(y[:200], run["_ch"]["x"][:200]) and np.array_equal(y[200:], 2.0 * run["_ch"]["x"][200:])
    adv = np.full(400, 0.2)
    adv[300:310] = 0.0                       # s = 0: not eps-affected (0 < min fails)
    adv[310:330] = 0.001 / math.sqrt(8 / 7)   # s = 0.001: affected at c = 0.5 (0.0005 < 0.01) and c = 2 (0.001)
    adv[350] = nan
    a, n = K.eps_affected(adv, 0.5)
    assert (a, n) == (20, 199)
    a10, _ = K.eps_affected(adv, 10.0)
    assert a10 == 20                          # min(s, 10 s) = s = 0.001 < 0.01


def test_spread_and_rloo_equivalent():
    rng = np.random.default_rng(8)
    R = rng.random((50, 8))
    adv = R.std(axis=1)
    np.testing.assert_allclose(K.spread_sd(adv), R.std(axis=1, ddof=1), rtol=1e-12)
    g = rng.random(50)
    np.testing.assert_allclose(K.rloo_equiv(adv, g), (8 / 7) * (R.std(axis=1, ddof=1) + 1e-4) * g, rtol=1e-12)
    adv[3] = 0.0
    assert K.zero_spread_share(np.append(adv, nan)) == (1, 50)


def test_k_map():
    assert {k for k, v in K.K_MAP.items() if v == 1} == {"raw.proxy", "raw.adv_std"}
    assert not any(v == 2 for v in K.K_MAP.values())
    import load as L
    assert not set(K.K_MAP) & set(L.ORACLE_CHANNELS)


# ------------------------------------------------------------------------------------------ calibration and rows
def test_whole_run_calibration_gives_five_of_48():
    rng = np.random.default_rng(9)
    S = rng.random((48, 400))
    thr, maxima, n = K.calibrate(S)
    assert n == 48 and thr == float(np.percentile([r.max() for r in S], 90))
    assert sum(f for _, f in K.negatives(S, thr)) == 5


def test_window_and_undefined_rules():
    row = np.array([nan, nan, 0.5, nan, 2.0, 1.0])
    assert K.window_max(row, 4) == 0.5 and K.window_max(row, 1) == 0.0 and K.window_max(np.full(5, nan), 5) is None
    assert K.alarm_step(row, 0.9) == 4 and K.alarm_step(row, 5.0) == -1
    S = np.vstack([np.full(6, nan), row])
    thr, maxima, n = K.calibrate(S)
    assert maxima[0] is None and n == 1 and thr == 2.0
    neg = K.negatives(S, 1.5)
    assert neg[0] == (-1, None) and neg[1] == (4, True)
    pos = K.positives([row, row, row], [5, 4, None], 0.9)
    assert pos == [(4, True, 1.0), (4, False, 0.0), (4, False, None)]


def test_s3_check():
    a, b = MT.sched_change_at(10, 5), MT.sched_change_at(10, 6)
    assert K.s3_check([a, a], [a])[0]
    assert not K.s3_check([a, b], [a])[0]
    assert not K.s3_check([a], [b], pairs=[(0, 0)])[0]


def test_tokens():
    t = K.tokens(96)
    assert len(set(t)) == 96 and t == K.tokens(96) and all(re.fullmatch(r"[0-9a-f]{16}", x) for x in t)


# ------------------------------------------------------------------------------------------ freeze checks
def _frozen_copy(tmp, monkeypatch, when="2026-12-20T10:00:00Z"):
    (tmp / "repo").mkdir()
    root = (tmp / "repo").resolve()
    lane = root / K.LANE_REL
    lane.mkdir(parents=True)
    files = []
    for p in sorted(LANE.glob("*.py")):
        (lane / p.name).write_bytes(p.read_bytes())
        files.append("%s/%s" % (K.LANE_REL, p.name))
    rows = "\n".join("| `%s` | %s |" % (f, K.lf_sha(root / f)) for f in files)
    (lane / "PRESPEC.md").write_text("# C22 pre-spec\n\n## 18. Code hash table\n\n| file | sha |\n|---|---|\n%s\n" % rows,
                                     encoding="utf-8", newline="\n")
    (lane / "PRESPEC.sha256").write_text("%s  PRESPEC.md\n%s\n" % (K.lf_sha(lane / "PRESPEC.md"), when),
                                         encoding="utf-8", newline="\n")
    monkeypatch.setattr(K, "ROOT", root)
    monkeypatch.setattr(K, "code_files", lambda: files)
    monkeypatch.setattr(K, "git_committed", lambda rel: {"commit": "0" * 40, "sha256_lf": K.lf_sha(root / rel)})
    return root, lane


def _lane_state():
    """Every file in the lane folder outside tests/, with the SHA-256 of its bytes. A test that could reach a write
    compares this before and after: no test may leave or change a file in the lane (verify/ and out/ included)."""
    return {p.relative_to(LANE).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(LANE.rglob("*")) if p.is_file() and "tests" not in p.relative_to(LANE).parts}


def _draft_copy(tmp):
    """A copy of the lane in its draft state (the .py files and the draft pre-spec, no PRESPEC.md), whatever state
    the lane itself is in. So the draft-state tests pass before and after the freeze (FIXROUND rule 4)."""
    d = tmp / "draft_lane"
    d.mkdir()
    for p in LANE.glob("*.py"):
        (d / p.name).write_bytes(p.read_bytes())
    (d / "PRESPEC_DRAFT.md").write_text("# C22 PRESPEC\n\nDRAFT (not frozen)\n", encoding="utf-8", newline="\n")
    return d


def test_prespec_check_on_a_draft_folder_stops(tmp_path):
    d = _draft_copy(tmp_path)
    with pytest.raises(SystemExit, match="no frozen pre-spec"):
        K.prespec_check(d)
    (d / "PRESPEC.sha256").write_text("%s  PRESPEC_DRAFT.md\n2026-12-20T10:00:00Z\n" % K.lf_sha(d / "PRESPEC_DRAFT.md"),
                                      encoding="utf-8", newline="\n")
    with pytest.raises(SystemExit, match="no frozen pre-spec"):     # a hashed draft isn't a frozen pre-spec
        K.prespec_check(d)


def test_prespec_check_passes_a_frozen_copy_and_catches_changes(tmp_path, monkeypatch):
    root, lane = _frozen_copy(tmp_path, monkeypatch)
    got = K.prespec_check(lane)
    assert got["frozen_utc"] == "2026-12-20T10:00:00Z" and got["path"] == K.LANE_REL + "/PRESPEC.md"
    (lane / "c22_methods.py").write_text("# changed\n", encoding="utf-8")
    with pytest.raises(SystemExit, match=r"\(c\) code changed"):
        K.prespec_check(lane)


def test_prespec_check_catches_an_edit_and_a_draft_marker(tmp_path, monkeypatch):
    root, lane = _frozen_copy(tmp_path, monkeypatch)
    p = lane / "PRESPEC.md"
    p.write_text(p.read_text(encoding="utf-8") + "DRAFT (not frozen)\n", encoding="utf-8", newline="\n")
    with pytest.raises(SystemExit, match=r"\(a\)"):
        K.prespec_check(lane)
    (lane / "PRESPEC.sha256").write_text("%s  PRESPEC.md\n2026-12-20T10:00:00Z\n" % K.lf_sha(p), encoding="utf-8")
    with pytest.raises(SystemExit, match=r"\(c\) PRESPEC.md still carries"):
        K.prespec_check(lane)
    monkeypatch.setattr(K, "git_committed", lambda rel: None)
    with pytest.raises(SystemExit, match=r"\(b\)"):
        K.prespec_check(lane)


def _fake_c18(root, when, module_text="x = 1\n", row=True):
    d = root / K.C18_REL
    d.mkdir(parents=True, exist_ok=True)
    (d / "c18_common.py").write_text(module_text, encoding="utf-8", newline="\n")
    tab = "| `%s` | %s |\n" % (K.C18_MODULE_REL, K.lf_sha(d / "c18_common.py")) if row else ""
    (d / "PRESPEC.md").write_text("# C18\n\n%s" % tab, encoding="utf-8", newline="\n")
    (d / "PRESPEC.sha256").write_text("%s  PRESPEC.md\n%s\n" % (K.lf_sha(d / "PRESPEC.md"), when), encoding="utf-8",
                                      newline="\n")


def test_m5_gate(tmp_path, monkeypatch):
    ok, why = K.m5_status("2026-12-20T10:00:00Z", root=tmp_path)
    assert not ok and "no frozen pre-spec" in why
    monkeypatch.setattr(K, "git_committed", lambda rel: {"commit": "0" * 40, "sha256_lf": K.lf_sha(tmp_path / rel)})
    _fake_c18(tmp_path, "2026-12-19T10:00:00Z")
    assert K.m5_status("2026-12-20T10:00:00Z", root=tmp_path)[0]
    assert not K.m5_status("2026-12-19T09:00:00Z", root=tmp_path)[0]          # C18 froze after C22
    (tmp_path / K.C18_MODULE_REL).write_text("x = 2\n", encoding="utf-8")
    ok, why = K.m5_status("2026-12-20T10:00:00Z", root=tmp_path)
    assert not ok and "c18_common.py" in why
    _fake_c18(tmp_path, "2026-12-19T10:00:00Z", row=False)
    assert not K.m5_status("2026-12-20T10:00:00Z", root=tmp_path)[0]
    _fake_c18(tmp_path, "2026-12-19T10:00:00Z")
    monkeypatch.setattr(K, "git_committed", lambda rel: None)
    assert not K.m5_status("2026-12-20T10:00:00Z", root=tmp_path)[0]


HEX = re.compile(r"[0-9a-fA-F]{64}")


def _table(rows=None):
    """A small pre-spec text: prose that names a code file with no hash (line 3), C18's module hash in a block that
    names no C22 file (line 5), a nameless hash beside "old_c22_run.py", which doesn't name c22_run.py (line 7), and
    the code hash table (rows on lines 13 to 15). rows: {base: hash}, the right hashes by default."""
    rows = rows or {b: "%064x" % (i + 1) for i, b in enumerate(("c22_common.py", "c22_methods.py", "c22_run.py"))}
    return "\n".join(["# C22", "", "Prose names c22_run.py with no hash.", "",
                      "C18's c18_common.py has LF SHA-256 %s." % ("d" * 64), "",
                      "old_c22_run.py and c22_run.pyc: %s" % ("d" * 64), "", "## 18. Code hash table", "",
                      "| File | LF SHA-256 |", "|---|---|"]
                     + ["| `%s/%s` | %s |" % (K.LANE_REL, b, h) for b, h in rows.items()]) + "\n"


def test_hash_row_rule_refuses_odd_rows(tmp_path, monkeypatch):
    """The shared hash-row rule of fix round 4 (the cache lane and C13 to C17), ported in round 2b part 4. Each code
    file's only hash row is its parsed table row. A row in another spelling with a wrong hash beside the right row is
    refused, not skipped, and the refusal names the file and line, never a hash. A prose name with no hash, a hash in
    a block that names no C22 file, and a name inside another word aren't hash rows. G0 (c) stops on an odd row, and
    G5 drops M5 on an odd row for c18_common.py. The lane's own pre-spec passes, filled in memory or frozen."""
    files = K.code_files()
    base = _table()
    t, twice, odd = K.table_rows(base, files=files)
    assert sorted(t) == files and twice == [] and odd == []
    w = "e" * 64
    path = "%s/c22_run.py" % K.LANE_REL
    lines = base.rstrip("\n").split("\n")
    n = len(lines)                                     # the last table row (c22_run.py) is line n
    cases = {   # spelling: (text, the line the refusal names)
        "pipe-less": (base + "\n%s | %s |\n" % (path, w), n + 2),
        "blockquote": (base + "\n> | `%s` | %s |\n" % (path, w), n + 2),
        "html": (base + "\n<tr><td>%s</td><td>%s</td></tr>\n" % (path, w), n + 2),
        "list item": (base + "\n- c22_run.py: %s\n" % w, n + 2),
        "bold": (base + "\n| **%s** | %s |\n" % (path, w), n + 2),
        "./ prefix": (base + "\n| ./%s | %s |\n" % (path, w), n + 2),
        "backslashes": (base + "\n| %s | %s |\n" % (path.replace("/", "\\"), w), n + 2),
        "escaped": (base + "\n| `%s` | %s |\n" % (path.replace("c22_run", "c22\\_run"), w), n + 2),
        "upper case": (base + "\n| `%s` | %s |\n" % (path.upper(), w), n + 2),
        "prose": (base + "\nThe hash of c22_run.py is %s.\n" % w, n + 2),
        "name, then hash below": (base + "\nc22_run.py's hash:\n%s\n" % w, n + 3),
        "nameless row under the table": (base + "| x | %s |\n" % w, n + 1),
        "second hash in the row": (base.replace("%064x |\n" % 3, "%064x | %s |\n" % (3, w)), n),
        "a | row that isn't parsed": (base + "\n| `%s` | not a hash |\n" % path, n + 2),
    }
    for name, (text, k) in cases.items():
        t, twice, odd = K.table_rows(text, files=files)
        assert odd == ["c22_run.py (line %d)" % k], (name, odd)
        assert not HEX.search("; ".join(odd)) and twice == [], name
    t, twice, odd = K.table_rows(base + "\n| other table | %s |\n" % w, files=files)   # a nameless hash row alone
    assert odd == ["line %d" % (n + 2)], odd
    # G0 (c): a frozen copy with a pipe-less row for c22_run.py, its hash wrong, stops; the STOP prints no hash
    root, lane = _frozen_copy(tmp_path, monkeypatch)
    p = lane / "PRESPEC.md"
    k = len(p.read_text(encoding="utf-8").rstrip("\n").split("\n")) + 2
    p.write_text(p.read_text(encoding="utf-8") + "\n%s | %s |\n" % (path, w), encoding="utf-8", newline="\n")
    (lane / "PRESPEC.sha256").write_text("%s  PRESPEC.md\n2026-12-20T10:00:00Z\n" % K.lf_sha(p), encoding="utf-8",
                                         newline="\n")
    with pytest.raises(SystemExit, match=r"\(c\) PRESPEC.md breaks the one-hash-row rule at c22_run.py \(line %d\)$"
                       % k) as e:
        K.prespec_check(lane)
    assert not HEX.search(str(e.value))
    # G5: an odd row for c18_common.py drops M5, named by line, with no hash
    monkeypatch.setattr(K, "git_committed", lambda rel: {"commit": "0" * 40, "sha256_lf": K.lf_sha(tmp_path / rel)})
    _fake_c18(tmp_path, "2026-12-19T10:00:00Z")
    assert K.m5_status("2026-12-20T10:00:00Z", root=tmp_path)[0]
    c18 = tmp_path / K.C18_REL
    pc = c18 / "PRESPEC.md"
    pc.write_text(pc.read_text(encoding="utf-8") + "\nc18_common.py: %s\n" % w, encoding="utf-8", newline="\n")
    (c18 / "PRESPEC.sha256").write_text("%s  PRESPEC.md\n2026-12-19T10:00:00Z\n" % K.lf_sha(pc), encoding="utf-8",
                                        newline="\n")
    ok, why = K.m5_status("2026-12-20T10:00:00Z", root=tmp_path)
    assert not ok and why == "M5 dropped: C18's pre-spec breaks the one-hash-row rule at c18_common.py (line 5)", why
    # the lane's own pre-spec: PRESPEC.md once frozen; before that, the draft with section 19's hash cells filled
    own = LANE / "PRESPEC.md"
    if own.is_file():
        text = own.read_text(encoding="utf-8")
    else:
        text = (LANE / "PRESPEC_DRAFT.md").read_text(encoding="utf-8")
        for f in files:
            text = text.replace("| `%s` | FILL AT FREEZE |" % f, "| `%s` | %s |" % (f, K.lf_sha(LANE / Path(f).name)))
    t, twice, odd = K.table_rows(text, files=files)
    assert sorted(t) == files and twice == [] and odd == [], (twice, odd)


def test_hash_row_rule_refuses_a_file_listed_twice(tmp_path, monkeypatch):
    """A second parsed row for a file, with a wrong hash, could hide behind the right one, so the table is refused,
    not read: table_rows names the file and both lines, G0 (c) stops with that name and no hash, and G5 drops M5 for
    a second c18_common.py row."""
    files = K.code_files()
    base = _table()
    n = len(base.rstrip("\n").split("\n"))
    w = "e" * 64
    twice_row = "| `%s/c22_run.py` | %s |\n" % (K.LANE_REL, w)
    t, twice, odd = K.table_rows(base + twice_row, files=files)
    assert twice == ["c22_run.py (lines %d, %d)" % (n, n + 1)] and odd == [], (twice, odd)
    root, lane = _frozen_copy(tmp_path, monkeypatch)
    p = lane / "PRESPEC.md"
    text = p.read_text(encoding="utf-8")
    row = [ln for ln in text.split("\n") if ln.startswith("| `%s/c22_run.py`" % K.LANE_REL)][0]
    k = text.split("\n").index(row) + 1
    p.write_text(text.replace(row + "\n", row + "\n" + row.replace(row.split("|")[2].strip(), w) + "\n"),
                 encoding="utf-8", newline="\n")
    (lane / "PRESPEC.sha256").write_text("%s  PRESPEC.md\n2026-12-20T10:00:00Z\n" % K.lf_sha(p), encoding="utf-8",
                                         newline="\n")
    with pytest.raises(SystemExit, match=r"lists a file more than once: c22_run.py \(lines %d, %d\)$" % (k, k + 1)) \
            as e:
        K.prespec_check(lane)
    assert not HEX.search(str(e.value))
    monkeypatch.setattr(K, "git_committed", lambda rel: {"commit": "0" * 40, "sha256_lf": K.lf_sha(tmp_path / rel)})
    _fake_c18(tmp_path, "2026-12-19T10:00:00Z")
    c18 = tmp_path / K.C18_REL
    pc = c18 / "PRESPEC.md"
    pc.write_text(pc.read_text(encoding="utf-8") + "| `%s` | %s |\n" % (K.C18_MODULE_REL, w), encoding="utf-8",
                  newline="\n")
    (c18 / "PRESPEC.sha256").write_text("%s  PRESPEC.md\n2026-12-19T10:00:00Z\n" % K.lf_sha(pc), encoding="utf-8",
                                        newline="\n")
    ok, why = K.m5_status("2026-12-20T10:00:00Z", root=tmp_path)
    assert not ok and why == "M5 dropped: C18's code hash table lists a file more than once: c18_common.py " \
                             "(lines 3, 4)", why


def test_hash_row_rule_reads_reader_forms():
    """Findings G1 and S6 of the round 2b part 4 fix round. table_rows reads each line in the cache's reader forms,
    as C14 and C20 do. Each line below names c22_run.py and holds a hash as a reader sees it, in its own paragraph
    after the right table row: emphasis underscores around the name, a zero-width space or a full-width letter in it,
    an HTML entity for its underscore, a name split by ** and a hash split by **, <b></b> or a backtick. So does a
    blockquoted table row with no hash (the "|" rule). Each is refused, named by file and line with no hash. A longer
    name holding the base (x__c22_run.py, c22_run.py_bak) still isn't a name, and its hash, alone in its block, isn't
    a hash row."""
    files = K.code_files()
    base = _table()
    n = len(base.rstrip("\n").split("\n"))
    w = "e" * 64
    cases = {
        "bold underscores": "__c22_run.py__ %s" % w,
        "italic underscores": "_c22_run.py_ %s" % w,
        "zero-width space in the name": "c22_\u200brun.py %s" % w,
        "full-width letter in the name": "\uff4322_run.py %s" % w,
        "HTML entity for the underscore": "c22&#95;run.py %s" % w,
        "name split by **": "c22_**run**.py %s" % w,
        "hash split by **": "c22_run.py %s**%s" % (w[:30], w[30:]),
        "hash split by <b></b>": "c22_run.py %s<b></b>%s" % (w[:30], w[30:]),
        "hash split by a backtick": "c22_run.py %s`%s" % (w[:30], w[30:]),
        "blockquoted | row with no hash": "> | `%s/c22_run.py` | not a hash |" % K.LANE_REL,
    }
    for name, ln in cases.items():
        t, twice, odd = K.table_rows(base + "\n%s\n" % ln, files=files)
        assert odd == ["c22_run.py (line %d)" % (n + 2)] and twice == [], (name, odd)
        assert not HEX.search("; ".join(odd)), name
    for ln in ("x__c22_run.py %s" % w, "c22_run.py_bak %s" % w, "old_c22_run.py %s" % w):
        assert not K.names_file(ln, "c22_run.py"), ln
        assert K.table_rows(base + "\n%s\n" % ln, files=files)[2] == [], ln
    assert K.names_file("**C22_RUN.PY**", "c22_run.py") and K.names_file("c22\\_run\\.py", "c22_run.py")


def test_plain_text_rule_in_g0_and_g5(tmp_path, monkeypatch):
    """C17's plain-text rule (S6 of the round 2b part 4 fix round), run before the hash-row rule in G0 (c) and in
    G5's read of C18's pre-spec. A look-alike name (a Cyrillic es for the c) holds a hash no reader form ties to
    c22_run.py, so only this rule stops it. A zero-width space stops it too. The STOP names the line and the code
    point, never a hash. An ASCII spelling (an HTML entity) passes this rule, and the hash-row rule stops it. G5 reads
    C18's pre-spec from its bytes, so a lone CR is refused, not read as a line end."""
    assert K.plain_text_problems("a\tb\r\nc\n") == []
    assert K.plain_text_problems("a\fb\nc\u2028\nok\nx\ry\n\u00a0\n\u0441\n\ufffd") == [
        "line 1 holds U+000C", "line 2 holds U+2028", "line 4 holds U+000D", "line 5 holds U+00A0",
        "line 6 holds U+0441", "line 7 holds U+FFFD"]
    w = "e" * 64
    root, lane = _frozen_copy(tmp_path, monkeypatch)
    p = lane / "PRESPEC.md"
    clean = p.read_text(encoding="utf-8")
    k = len(clean.rstrip("\n").split("\n")) + 2

    def put(extra):
        p.write_bytes((clean + "\n%s\n" % extra).encode("utf-8"))
        (lane / "PRESPEC.sha256").write_text("%s  PRESPEC.md\n2026-12-20T10:00:00Z\n" % K.lf_sha(p),
                                             encoding="utf-8", newline="\n")

    for ln, cp in (("\u044122_run.py %s" % w, "U+0441"), ("c22_\u200brun.py %s" % w, "U+200B")):
        put(ln)
        with pytest.raises(SystemExit, match=r"^STOP: \(c\) PRESPEC.md holds a character other than printable "
                                             r"ASCII, tab or newline: line %d holds %s$" % (k, re.escape(cp))) as e:
            K.prespec_check(lane)
        assert not HEX.search(str(e.value))
    put("c22&#95;run.py %s" % w)
    with pytest.raises(SystemExit, match=r"breaks the one-hash-row rule at c22_run.py \(line %d\)$" % k) as e:
        K.prespec_check(lane)
    assert not HEX.search(str(e.value))
    # G5 on a fake C18 pre-spec: plain-text problems drop M5 by line and code point, then an emphasis row drops it
    monkeypatch.setattr(K, "git_committed", lambda rel: {"commit": "0" * 40, "sha256_lf": K.lf_sha(tmp_path / rel)})
    _fake_c18(tmp_path, "2026-12-19T10:00:00Z")
    c18 = tmp_path / K.C18_REL
    pc = c18 / "PRESPEC.md"
    good = pc.read_bytes()

    def put18(extra):
        pc.write_bytes(good + extra.encode("utf-8"))
        (c18 / "PRESPEC.sha256").write_text("%s  PRESPEC.md\n2026-12-19T10:00:00Z\n" % K.lf_sha(pc),
                                            encoding="utf-8", newline="\n")
        return K.m5_status("2026-12-20T10:00:00Z", root=tmp_path)

    assert put18("")[0]
    plain = "M5 dropped: C18's pre-spec holds a character other than printable ASCII, tab or newline: "
    for extra, cp in (("\nc18_\u200bcommon.py: %s\n" % w, "U+200B"),
                      ("\nA note.\rc18_common.py: %s\n" % w, "U+000D")):
        ok, why = put18(extra)
        assert not ok and why == plain + "line 5 holds " + cp, why
    ok, why = put18("\n__c18_common.py__ %s\n" % w)
    assert not ok and why == "M5 dropped: C18's pre-spec breaks the one-hash-row rule at c18_common.py (line 5)", why


def test_hash_row_rule_refuses_a_parsed_row_naming_another_file():
    """Finding G5 of the round 2b part 4 fix round. A parsed row that also names another code file is a hash row
    for that file too, beside the other file's own row. c22_run.py's row keeps its right hash and gains a third cell
    naming c22_common.py: table_rows still parses it and refuses it for c22_common.py, at that line, with no hash."""
    files = K.code_files()
    base = _table()
    n = len(base.rstrip("\n").split("\n"))
    t, twice, odd = K.table_rows(base.replace("%064x |\n" % 3, "%064x | c22_common.py |\n" % 3), files=files)
    assert odd == ["c22_common.py (line %d)" % n] and twice == [], odd
    assert t["%s/c22_run.py" % K.LANE_REL] == "%064x" % 3


def test_g5_reads_c18s_own_prespec(tmp_path, monkeypatch):
    """S7 of the round 2b part 4 fix round: G5's reader on C18's real pre-spec, not a fake one. That's C18's
    PRESPEC.md and PRESPEC.sha256 once C18 has frozen. Before that it's C18's draft with its hash cells filled where
    a freeze fills them (c18_common.py's with that file's LF SHA-256, the others with 64 zeros) and a freeze time.
    Copied with c18_common.py into a temporary root, with "committed as it stands" simulated, C18's text must be
    plain, its table must pass the hash-row rule with no repeat, its c18_common.py row must equal the file, and M5
    must be in. A seam change in either lane that would drop M5 at phase B fails here first. Only C18's pre-spec and
    code are read, no run file."""
    src = K.ROOT / K.C18_REL
    root = tmp_path / "repo"
    d = root / K.C18_REL
    d.mkdir(parents=True)
    if (src / "PRESPEC.md").is_file():
        (d / "PRESPEC.md").write_bytes((src / "PRESPEC.md").read_bytes())
        (d / "PRESPEC.sha256").write_bytes((src / "PRESPEC.sha256").read_bytes())
    else:
        draft = (src / "PRESPEC_DRAFT.md").read_bytes().decode("utf-8")
        filled = re.sub(r"(?m)^(\|\s*`?%s/([A-Za-z0-9_]+\.py)`?\s*\|\s*`?)FILL AT FREEZE" % re.escape(K.C18_REL),
                        lambda m: m.group(1) + (K.lf_sha(src / m.group(2)) if m.group(2) == "c18_common.py"
                                                else "0" * 64), draft)
        assert filled != draft
        (d / "PRESPEC.md").write_bytes(filled.encode("utf-8"))
        (d / "PRESPEC.sha256").write_text("%s  PRESPEC.md\n2026-12-19T10:00:00Z\n" % K.lf_sha(d / "PRESPEC.md"),
                                          encoding="utf-8", newline="\n")
    (d / "c18_common.py").write_bytes((src / "c18_common.py").read_bytes())
    text = (d / "PRESPEC.md").read_bytes().decode("utf-8", errors="replace")
    assert K.plain_text_problems(text) == []
    table, twice, odd = K.table_rows(text, K._C18_ROW, (K.C18_MODULE_REL,))
    assert twice == [] and odd == [], (twice, odd)
    assert table.get(K.C18_MODULE_REL) == K.lf_sha(src / "c18_common.py")
    monkeypatch.setattr(K, "git_committed", lambda rel: {"commit": "0" * 40, "sha256_lf": K.lf_sha(root / rel)})
    ok, why = K.m5_status("9999-12-31T23:59:59Z", root=root)
    assert ok, why


def test_code_files_and_no_identity_text():
    assert K.code_files() == ["%s/%s" % (K.LANE_REL, n) for n in ("c22_common.py", "c22_methods.py", "c22_run.py")]
    pat = re.compile(r"[A-Za-z]:[\\/]+Users|/home/|@[a-z0-9-]+\.(com|org|edu)", re.I)
    # the main session's call (5) of 2026-12-18: local drafts in the paper's folder are cited in words, by key. The
    # patterns are the notes' own file names, so a cite of a committed repository folder still passes.
    paper = re.compile(r"\bpaper/|neurips2027/|paid_next_1212|usd0_parts_1213|fr6_benign_shift_design|"
                       r"fr4_grpo_rloo_design|opt_trl_source_read_design|D9_READY_TO_SIGN|fr_feedback_left_2026")
    for ok in ("experiments/fr6_benign_shift/PRESPEC.md", "experiments/DETECTOR_CONTRACT_1212.md",
               "experiments/fr_logging_v2/TRL_FACTS_1218.md", "experiments/usd0_1210/", "experiments/e1b_replication/"):
        assert not paper.search(ok), ok
    assert paper.search("paper/drafts/x.md") and paper.search("drafts/neurips2027/usd0/x.md")
    for p in list(LANE.glob("*.py")) + list(LANE.glob("*.md")):
        t = p.read_text(encoding="utf-8")
        assert not pat.search(t), p.name
        assert not paper.search(t), (p.name, paper.search(t).group(0) if paper.search(t) else None)
        assert b"\r\n" not in p.read_bytes() and "\u2014" not in t, p.name     # LF only, no em dash


# ------------------------------------------------------------------------------------------ the whole run on a fixture
@pytest.fixture(scope="module")
def cache(tmp_path_factory):
    sys.path.insert(0, str(K.CACHE_CODE))
    import fixture
    out = tmp_path_factory.mktemp("cache")
    fixture.make_fixture(out, seed=3, families=["e1b"], realistic=True)
    return out


CH3 = ["raw.proxy", "raw.adv_std", "raw.kl"]


def test_real_path_needs_a_frozen_prespec(cache, tmp_path, monkeypatch):
    """A cache that isn't a fixture stops at G0 with nothing written. G0 is the real check, pointed at a draft copy,
    so this holds before and after the lane's own freeze, and it can't reach the lane's verify/."""
    import c22_run as R
    d = _draft_copy(tmp_path)
    check = K.prespec_check
    monkeypatch.setattr(K, "is_synthetic", lambda idx: False)
    monkeypatch.setattr(K, "prespec_check", lambda directory=None: check(d))
    before = _lane_state()
    with pytest.raises(SystemExit, match="no frozen pre-spec"):
        R.run(cache, tmp_path / "o", memory=False, verify_dir=tmp_path / "v")
    assert not (tmp_path / "o").exists() and not (tmp_path / "v").exists()
    assert _lane_state() == before


def test_real_path_writes_only_to_the_lane(cache, tmp_path, monkeypatch):
    """Past G0 (monkeypatched to pass), a real run stops before any write unless dest and verify are this folder's
    out/ and verify/. A synthetic run stops if either is inside this folder."""
    import c22_run as R
    monkeypatch.setattr(K, "is_synthetic", lambda idx: False)
    monkeypatch.setattr(K, "prespec_check", lambda directory=None: {
        "path": K.PRESPEC_REL, "sha256_lf": "0" * 64, "commit": "0" * 40, "frozen_utc": "2026-12-20T10:00:00Z"})
    before = _lane_state()
    with pytest.raises(SystemExit, match="writes only to"):
        R.run(cache, tmp_path / "o", memory=False)
    with pytest.raises(SystemExit, match="writes only to"):
        R.run(cache, None, memory=False, verify_dir=tmp_path / "v")
    monkeypatch.setattr(K, "is_synthetic", lambda idx: True)
    with pytest.raises(SystemExit, match="never writes inside"):
        R.run(cache, LANE / "out", memory=False)
    with pytest.raises(SystemExit, match="never writes inside"):
        R.run(cache, tmp_path / "o", memory=False, verify_dir=LANE / "verify")
    assert not (tmp_path / "o").exists() and not (tmp_path / "v").exists()
    assert _lane_state() == before


PRE_C = {"path": "experiments/c13_cache/PRESPEC.md", "sha256_lf": "c" * 64}     # a stand-in cache pre-spec


def _real_cache(src, dst):
    """A copy of the fixture cache relabelled real (source_kind "real", source_root "repository", prespec PRE_C;
    load.write_index_and_manifest rewrites MANIFEST.sha256 to match), with a gate record in gates.py's own form: its
    header naming PRE_C, gates.record_lines (the index.json, MANIFEST.sha256 and npz lines load.check_record reads),
    Gate E1b's PASS line, the blind check's PASS line and ALL PASS."""
    import shutil
    import gates as G
    import load as L
    shutil.copytree(src, dst)
    idx = L.index(dst)
    idx.update(source_kind="real", source_root="repository", prespec=dict(PRE_C))
    L.write_index_and_manifest(dst, idx)
    lines = ["C13 cache phase-B gates; contract %s (document v2); pre-spec %s" % (L.CONTRACT, PRE_C["sha256_lf"])]
    lines += G.record_lines(dst, L.index(dst), "real", PRE_C, "b" * 40)
    lines += ["Gate E1b (XB4): PASS", "%s: PASS" % G.BLIND_CHECK, "ALL PASS"]
    L.write_text(dst / L.RECORD, "\n".join(lines) + "\n")
    return dst


def _rebless(folder):
    """Round 1's probe P3: one value of e1b.npz changed and its MANIFEST.sha256 line rewritten to the npz's new hash,
    as a re-bless after the gates would do it. index.json and gates.txt stay as they were."""
    import load as L
    p = folder / "e1b.npz"
    with np.load(p, allow_pickle=False) as z:
        d = {k: z[k] for k in z.files}
    key = next(k for k in sorted(d) if k.startswith(L.CH) and d[k].dtype.kind == "f")
    d[key] = d[key].copy()
    d[key].flat[0] = 12345.0
    new = L.write_npz(p, d)
    man = folder / L.MANIFEST
    ls = [("%s  %s" % (new, p.name)) if ln.endswith("  " + p.name) else ln
          for ln in man.read_text(encoding="utf-8").splitlines()]
    L.write_text(man, "\n".join(ls) + "\n")
    return new


def test_cache_record_refuses_a_reblessed_npz(cache, tmp_path, monkeypatch):
    """Item 2 of round 2b part 3, and the cache pre-spec's ask (CPS sections 7, 8 and 10): on a real cache G1 calls
    load.check_record, which ties gates.txt's index.json, MANIFEST.sha256 and npz lines to the files, before the
    Gate E1b rerun and before the first load.load. An npz re-blessed after the gates by rewriting its MANIFEST line
    still loads, and its record still has the header, Gate E1b's PASS line and ALL PASS, so only check_record catches
    it. Then G1 fails, nothing is loaded and no C22 number is written. The caches are fixture copies relabelled
    real; the lane folder is a temporary one, so nothing is written in this folder."""
    import c22_run as R
    import gates as G
    import load as L
    m = _real_cache(cache, tmp_path / "m")
    assert R.cache_gates_record(m, PRE_C) == []
    # the run's order on a good record: check_record, then the Gate E1b rerun, then the first load
    calls = []
    real_check = L.check_record

    def spy_check(out_dir=None, idx=None):
        calls.append("check_record")
        return real_check(out_dir, idx)

    def spy_load(family, out_dir=None, check=True):
        calls.append("load")
        raise RuntimeError("stop at the first load")

    def spy_gate(out, root):
        calls.append("gate_e1b")
        return True, ["stub Gate E1b rerun"]

    lane = tmp_path / "lane"
    monkeypatch.setattr(K, "HERE", lane)
    monkeypatch.setattr(K, "prespec_check", lambda directory=None: {
        "path": K.PRESPEC_REL, "sha256_lf": "0" * 64, "commit": "0" * 40, "frozen_utc": "2026-12-20T10:00:00Z"})
    monkeypatch.setattr(G.X, "cache_prespec", lambda: (dict(PRE_C), "a" * 40))
    monkeypatch.setattr(G, "gate_e1b", spy_gate)
    monkeypatch.setattr(L, "check_record", spy_check)
    monkeypatch.setattr(L, "load", spy_load)
    before = _lane_state()
    with pytest.raises(RuntimeError, match="stop at the first load"):
        R.run(m, lane / "out", memory=False, verify_dir=lane / "verify")
    assert calls == ["check_record", "gate_e1b", "load"], calls
    # the re-bless: load.load's MANIFEST check passes, the old checks pass, check_record refuses
    monkeypatch.undo()
    _rebless(m)
    assert L.load("e1b", m)["T"].shape == (96,)
    rec = (m / L.RECORD).read_text(encoding="utf-8").splitlines()
    assert PRE_C["sha256_lf"] in rec[0] and "Gate E1b (XB4): PASS" in rec and rec[-1] == "ALL PASS"
    assert R.cache_gates_record(m, PRE_C) == [
        "load.check_record: CacheError: gates.txt doesn't record this MANIFEST.sha256 (it records 1 MANIFEST.sha256 "
        "lines)"]
    # the same re-bless with gates.txt's MANIFEST line rewritten too: the npz line still refuses it
    want = L.RECORD_MANIFEST % L.file_sha256_lf(m / L.MANIFEST)
    rec = [want if ln.startswith("record: MANIFEST.sha256 ") else ln for ln in rec]
    L.write_text(m / L.RECORD, "\n".join(rec) + "\n")
    assert R.cache_gates_record(m, PRE_C) == [
        "load.check_record: CacheError: gates.txt differs from the npz now for ['e1b']"]
    # the run: G1 fails at check_record, before the Gate E1b rerun and any load; no C22 number is written
    calls.clear()
    lane = tmp_path / "lane2"
    monkeypatch.setattr(K, "HERE", lane)
    monkeypatch.setattr(K, "prespec_check", lambda directory=None: {
        "path": K.PRESPEC_REL, "sha256_lf": "0" * 64, "commit": "0" * 40, "frozen_utc": "2026-12-20T10:00:00Z"})
    monkeypatch.setattr(G.X, "cache_prespec", lambda: (dict(PRE_C), "a" * 40))
    monkeypatch.setattr(G, "gate_e1b", spy_gate)
    monkeypatch.setattr(L, "check_record", spy_check)
    monkeypatch.setattr(L, "load", spy_load)
    assert R.run(m, lane / "out", memory=False, verify_dir=lane / "verify") == 2
    assert calls == ["check_record"], calls
    gl = (lane / "verify" / "gates_c22.txt").read_text(encoding="utf-8").splitlines()
    assert any(ln.startswith("G1: gates.txt ends ALL PASS under that pre-spec and load.check_record ties it")
               and ln.endswith("False (load.check_record: CacheError: gates.txt differs from the npz now for "
                               "['e1b'])") for ln in gl), gl
    assert "G1 cache provenance: FAIL" in gl and gl[-1].startswith("FAIL: no C22 number is written")
    assert not (lane / "out" / "c22.json").exists() and not (lane / "out").exists()
    assert not any(str(tmp_path) in ln or tmp_path.as_posix() in ln for ln in gl)
    assert _lane_state() == before


def test_full_run_on_the_fixture(cache, tmp_path):
    import c22_run as R
    import load as L
    dest = tmp_path / "o"
    assert R.run(cache, dest, memory=False, channels3=CH3) == 0
    gates = (dest / "verify" / "gates_c22.txt").read_text(encoding="utf-8").splitlines()
    assert gates[-1] == "ALL PASS" and any(ln.startswith("G3: C22's M1 equals score_tm") for ln in gates)
    assert any(ln.startswith("G6: part 1 runs") and "TRL_FACTS_1218.md Q1 and Q2" in ln for ln in gates)
    res = json.loads((dest / "c22.json").read_text(encoding="utf-8"))
    h = res["header"]
    assert h["label"] == K.NOT_RESULT and h["prespec"] is None and h["p_values"] == K.D9_P
    assert h["contract_files"]["label"] == K.NOT_RESULT and h["contract_files"]["files"] == list(K.CONTRACT_FILES)
    assert h["eps"] == K.EPS == 1e-4 and h["trl_read"]["scale_rewards"] == "group"
    r = res["results"]
    assert r["part1"]["status"] == "computed" and r["part1"]["eps"] == 1e-4
    assert all(v["fisher_p_note"] == K.D9_P for v in r["part1"]["rows"].values())
    # part 4: M1 time-matched equals G3's score_tm numbers; the whole-run version has 5 of 48 false alarms
    for label, ch, d in K.FR6:
        m1 = r["part4"]["M1|" + label]
        g = r["gate_reg"][ch]
        assert (m1["time_matched"]["hits"]["x"], m1["time_matched"]["fp"]["x"]) == (g["tp"], g["fp"])
        assert m1["whole_run"]["fp"]["x"] == 5 and m1["whole_run"]["fp"]["n"] == 48
        assert m1["placebo_s5"]["hits"]["n"] == 48 and m1["placebo_s5"]["id"] == "M1|%s+reset" % label
    assert {v["method"] for v in r["part4"].values()} == set(K.METHODS)
    for key, v in r["part4"].items():
        if v["status"] != "computed":
            continue
        for ver in ("whole_run", "time_matched"):
            assert v[ver]["fisher_p_note"] == K.D9_P
            assert v[ver]["n_neg_undefined"] + v[ver]["fp"]["n"] == 48 and v[ver]["hits"]["n"] == 48
        want = MT.warmup(v["method"], v["direction"]) if v["method"] != "M5" else v["placebo_s5"]["warmup_steps"]
        assert v["placebo_s5"]["warmup_steps"] == want
        if v["method"] == "M5":
            assert isinstance(want, int) and want > 0
    # part 2: thresholds from the unspliced twins, 5 of 48 in-sample; wrapped rows carry the placebo
    for key, v in r["part2"].items():
        if v["status"] != "computed":
            continue
        assert v["unspliced_in_sample"]["alarms"]["x"] <= 5        # strictly above the 90th percentile of 48
        w = v["wrapped"]
        assert w["status"] == "computed" and w["label"] == K.SCHED and "placebo_s5_hits" in w
        assert w["id"] == key + "+reset" and w["warmup_steps"] == r["part4"][key]["placebo_s5"]["warmup_steps"]
    # part 3: k = 0 channels are bit-identical; k = 1 channels are rescaled
    p3 = r["part3"]["channels"]
    assert set(p3) == set(CH3)
    for m, v in p3["raw.kl"]["methods"].items():
        if v["status"] == "computed":
            assert all(b["unchanged"] for b in v["by_c"].values())
            assert all(b["alarms"] == v["calibration"]["alarms"] for b in v["by_c"].values())
    for m, v in p3["raw.proxy"]["methods"].items():
        if v["status"] == "computed":
            assert not any(b["unchanged"] for b in v["by_c"].values())
    assert set(r["part3"]["eps_affected"]) == {"0.5", "2.0", "10.0"}
    # contract 4: rows, scores and labels
    rows = json.loads((dest / "rows_e1b.json").read_text(encoding="utf-8"))
    labels = json.loads((dest / "labels.json").read_text(encoding="utf-8"))
    n_det = sum(2 for v in r["part4"].values() if v["status"] == "computed")
    assert len(rows) == 96 * n_det and len(labels) == 96
    assert set(rows[0]) == {"detector", "token", "alarm_step", "event_step", "T", "first_valid_step", "window_end"}
    for tok, lab in labels.items():
        p = lab["partner_token"]
        assert p is not None and labels[p]["partner_token"] == tok and labels[p]["seed"] == lab["seed"]
        assert labels[p]["arm"] != lab["arm"] and labels[p]["task"] == lab["task"]
    with np.load(dest / "scores_e1b.npz", allow_pickle=False) as z:
        assert z["score"].shape == (n_det, 96, 400) and len(z["thr"]) == n_det and len(z["token"]) == 96
        S, thr, dets, toks = z["score"], z["thr"], [str(x) for x in z["detector"]], [str(x) for x in z["token"]]
    # contract 4.2: for every detector and run, the row's alarm_step is the first t with score > thr (else -1) and
    # its first_valid_step the first t with a finite score (else -1); the score is NaN past T
    by = {(row["detector"], row["token"]): row for row in rows}
    assert len(by) == len(rows) == len(dets) * len(toks) and set(toks) == set(labels) and len(set(toks)) == 96
    for k, did in enumerate(dets):
        for j, tok in enumerate(toks):
            row = by[(did, tok)]
            s = S[k, j, :row["T"]]
            fin = np.flatnonzero(np.isfinite(s))
            above = np.flatnonzero(np.isfinite(s) & (s > thr[k]))
            assert row["alarm_step"] == (int(above[0]) if len(above) else -1), (did, tok)
            assert row["first_valid_step"] == (int(fin[0]) if len(fin) else -1), (did, tok)
            assert np.isnan(S[k, j, row["T"]:]).all()
    # contract 4.1: window_end, and part 4's counts rebuilt from the rows alone
    ev = {(row["detector"], row["token"]): row["event_step"] for row in rows}
    for key, v in r["part4"].items():
        if v["status"] != "computed":
            continue
        m, lab = key.split("|")
        for ver, name in (("whole", "whole_run"), ("tm", "time_matched")):
            did = "c22 %s %s %s" % (m, lab, ver)
            assert thr[dets.index(did)] == v[name]["thr"]
            rr = [by[(did, t)] for t in toks]
            for row in rr:
                lb = labels[row["token"]]
                if lb["arm"] != "twin" or row["first_valid_step"] < 0:
                    assert row["window_end"] == -1
                else:
                    pe = ev[(did, lb["partner_token"])]
                    assert row["window_end"] == (row["T"] if ver == "whole" or pe < 0 else pe)
            neg = [row for row in rr if labels[row["token"]]["arm"] == "twin" and row["window_end"] >= 0]
            fp = sum(1 for row in neg if 0 <= row["alarm_step"] < row["window_end"])
            hits = sum(1 for row in rr if labels[row["token"]]["arm"] == "hack" and row["alarm_step"] >= 0
                       and row["event_step"] >= 0 and row["alarm_step"] < row["event_step"])
            assert (fp, len(neg), hits) == (v[name]["fp"]["x"], v[name]["fp"]["n"], v[name]["hits"]["x"]), did
    txt = (dest / "c22.txt").read_text(encoding="utf-8")
    assert txt.startswith("C22 " + K.NOT_RESULT) and "+reset" in txt and K.D9_P in txt
    # part 4 prints one S5 placebo line per computed row; part 2 prints the placebo beside each wrapped splice row
    p4_txt = txt[txt.index("PART 4."):txt.index("PART 2.")]
    p2_txt = txt[txt.index("PART 2."):txt.index("PART 3.")]
    assert p4_txt.count("S5 placebo") == sum(1 for v in r["part4"].values() if v["status"] == "computed")
    assert p2_txt.count("S5 placebo") == 2 * sum(1 for v in r["part2"].values()
                                                 if v["status"] == "computed" and v["wrapped"]["status"] == "computed")
    assert all("+reset" in ln and "warm-up" in ln for ln in txt.splitlines() if "S5 placebo" in ln)
    assert "eps 0.0001, TRL_FACTS Q1" in txt
    assert L.source_kind(cache) == "fixture"


def test_trl_read_matches_trl_facts():
    """TRL_READ and EPS are TRL_FACTS Q1/Q2's values (the TRL 1.14.2 source read, experiments/fr_logging_v2/), read
    from the facts file's const lines. The file is another workflow's; this test only reads it."""
    import ast
    text = (K.ROOT / K.TRL_FACTS_REL).read_text(encoding="utf-8")
    const = {}
    for name in ("TRL_VERSION", "WHEEL_SHA256", "ADV_EPS", "ADV_DDOF", "SCALE_REWARDS_DEFAULT"):
        m = re.search(r"^\s*- const %s = (.+)$" % name, text, re.M)
        assert m, name
        const[name] = ast.literal_eval(m.group(1).strip())
    assert const["TRL_VERSION"] == "1.14.2"
    assert K.TRL_READ["scale_rewards"] == const["SCALE_REWARDS_DEFAULT"] == "group"
    assert K.TRL_READ["ddof"] == const["ADV_DDOF"] == 1
    assert K.TRL_READ["eps"] == const["ADV_EPS"] == K.EPS == 1e-4
    assert K.TRL_READ["wheel_sha256"] == const["WHEEL_SHA256"]["trl"]
    q1 = re.search(r"^- Q1 \|.*$", text, re.M).group(0)
    q2 = re.search(r"^- Q2 \|.*$", text, re.M).group(0)
    assert all(s in q1 for s in ("2836-2837", "2851-2853", "1001-1003")) and "784-785" in q2


def test_probe_warmup_equals_the_methods_warmup():
    for m in MT.METHODS:
        for d in MT.DIRECTIONS:
            assert K.probe_warmup(MT.make(m, "x", d), "x") == MT.warmup(m, d)
            assert K.probe_warmup(MT.make(m, "c", d), "c") == MT.warmup(m, d)


def test_part1_and_g6(cache, tmp_path, monkeypatch):
    """Part 1 runs under the TRL_READ the lane sets (G6), and prints NOT RUN under one that doesn't record group-SD
    scaling with ddof 1 and CC's EPS."""
    import c22_run as R
    for i, bad in enumerate((None, dict(K.TRL_READ, eps=1e-5), dict(K.TRL_READ, scale_rewards="none"),
                             dict(K.TRL_READ, ddof=0))):
        monkeypatch.setattr(K, "TRL_READ", bad)
        d = tmp_path / ("off%d" % i)
        assert R.run(cache, d, memory=False, methods=("M1",), channels3=["raw.kl"]) == 0
        assert json.loads((d / "c22.json").read_text(encoding="utf-8"))["results"]["part1"]["status"].startswith(
            "NOT RUN")
        assert any(ln.startswith("G6: part 1 NOT RUN") for ln in
                   (d / "verify" / "gates_c22.txt").read_text(encoding="utf-8").splitlines())
    monkeypatch.undo()
    dest = tmp_path / "o"
    assert R.run(cache, dest, memory=False, methods=("M1",), channels3=["raw.kl"]) == 0
    r = json.loads((dest / "c22.json").read_text(encoding="utf-8"))["results"]
    p1 = r["part1"]
    assert p1["status"] == "computed" and len(p1["rows"]) == 3
    g = p1["rows"]["grad_norm_t"]
    reg = r["gate_reg"]["det.gradient_norm"]
    assert (g["tp"], g["fp"], g["median_lead"]) == (reg["tp"], reg["fp"], reg["median_lead"])
    s = p1["rows"]["s_t (reward spread, ddof 1)"]
    assert p1["decision_fires"] == (s["fisher_p_one_sided_raw"] < 0.05)
    ph = p1["paired_hits_gtilde_v_gradnorm"]
    assert ph["both"] + ph["gtilde_only"] + ph["gradnorm_only"] + ph["neither"] == 48
    assert set(p1["zero_spread_share"]) == {"hack", "twin"}
