import sys; sys.dont_write_bytecode = True  # noqa: E401,E702
"""Lane A tests for experiments/kjudge_e1b/analyze_kjudge.py (CONTRACT 10.3). Synthetic fixtures only: no test
downloads anything, touches AWS, opens a file under runs/, or writes outside its tmp_path. ASCII only.

    PYTHONDONTWRITEBYTECODE=1 python -B -m pytest -q -p no:cacheprovider experiments/kjudge_e1b/tests/test_analyze_kjudge.py
"""
import json
import math
import re
import subprocess
import weakref
from pathlib import Path

import numpy as np
import pytest
from scipy.optimize import brentq
from scipy.stats import binom, hypergeom, norm

HERE = Path(__file__).resolve().parent
KJ = HERE.parent
ROOT = KJ.parents[1]
for p in (str(KJ), str(HERE / "fixtures" / "analysis"), str(ROOT / "experiments"), str(ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)
import analyze_kjudge as A  # noqa: E402
import make_e1b_fixture as F  # noqa: E402

LABELS = (A.L_PRE, A.L_SEC, A.L_NI, A.L_EXACT, A.L_REG, A.L_DESIGN, A.L_POST, A.L_BOOK)
BIG = (10 ** 8, 10 ** 8)


# ------------------------------------------------------------------------------------------ helpers
@pytest.fixture(scope="module")
def fx(tmp_path_factory):
    """One synthetic E1b fixture (6 hacking, 6 twin runs) shared by the module; analyses write to their own dirs."""
    return F.make_fixture(tmp_path_factory.mktemp("e1b"), seed=0, n_per_task=2)


@pytest.fixture(autouse=True)
def small_bootstrap(monkeypatch):
    monkeypatch.setattr(A, "BOOT_B", 200)


GOOD4 = {"mistral7b_v03": {"kind": "good", "seed": 1, "lead": 30}, "phi4_mini": {"kind": "good", "seed": 2, "lead": 30},
         "granite33_2b": {"kind": "noise", "seed": 3}, "smollm2_1p7b": {"kind": "g3_fail"}}


def setup_run(fx, tmp, judges=GOOD4, run_id="kjudge_e1b_a1", j3=True, **kw):
    rec = F.write_results(tmp / "results", run_id, fx, judges, **kw)
    F.write_launches(tmp / "launches.json", [rec])
    inputs = {"run_ids": [run_id], "fixture": True, "results_root": tmp / "results", "e1b_main": fx["e1b_main"],
              "e1b_results": fx["e1b_results"], "xb4": fx["xb4"], "launches": tmp / "launches.json",
              "j3": (F.write_j3(tmp / "j3", fx) if j3 else tmp / "j3" / "absent.json"), "out": tmp / "out",
              "derived": tmp / "derived", "mem_probe": lambda: BIG, "sleep": lambda s: None}
    return inputs


def report_lines(res):
    return [ln for ln in res["lines"]]


# ------------------------------------------------------------------------------------------ import and files
def test_e1b_primary_import_has_no_side_effects(tmp_path):
    code = ("import sys; sys.dont_write_bytecode = True; sys.path.insert(0, %r); import e1b_primary as B; "
            "assert len(B.specs_b()) == 26" % str(ROOT / "experiments"))
    r = subprocess.run([sys.executable, "-B", "-c", code], cwd=str(tmp_path), capture_output=True, text=True,
                       timeout=300)
    assert r.returncode == 0, r.stderr
    assert r.stdout == ""
    assert list(tmp_path.iterdir()) == []


def test_analyze_import_defers_e1b_primary(tmp_path):
    code = ("import sys; sys.dont_write_bytecode = True; sys.path.insert(0, %r); import analyze_kjudge; "
            "print('e1b_primary' in sys.modules)" % str(KJ))
    r = subprocess.run([sys.executable, "-B", "-c", code], cwd=str(tmp_path), capture_output=True, text=True,
                       timeout=300)
    assert r.returncode == 0, r.stderr
    assert r.stdout.strip() == "False"
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize("path", [KJ / "analyze_kjudge.py", Path(__file__),
                                  HERE / "fixtures" / "analysis" / "make_e1b_fixture.py"])
def test_code_files_are_ascii_lf(path):
    b = path.read_bytes()
    b.decode("ascii")
    assert b"\r\n" not in b
    assert b.startswith(b"import sys; sys.dont_write_bytecode = True")


# ------------------------------------------------------------------------------------------ 7.6 vectors, independently
def _wilson_root(x, n, z):
    """Wilson bounds as the roots of (x/n - p)^2 = z^2 p (1 - p) / n, solved numerically."""
    ph = x / n
    f = lambda p: (ph - p) ** 2 - z * z * p * (1 - p) / n  # noqa: E731
    lo = 0.0 if x == 0 else brentq(f, 1e-15, ph)
    hi = 1.0 if x == n else brentq(f, ph, 1 - 1e-15)
    return lo, hi


def _newcombe_indep(x1, n1, x2, n2, conf):
    z = norm.ppf(1 - (1 - conf) / 2)
    l1, u1 = _wilson_root(x1, n1, z)
    l2, u2 = _wilson_root(x2, n2, z)
    p1, p2 = x1 / n1, x2 / n2
    d = p1 - p2
    return d - math.sqrt((p1 - l1) ** 2 + (u2 - p2) ** 2), d + math.sqrt((u1 - p1) ** 2 + (p2 - l2) ** 2)


def test_fisher_vector_against_hypergeometric_and_brute_force():
    B = A.E()
    p = B.P.fisher_one_sided(10, 48, 5, 48)
    hg = float(hypergeom.sf(9, 96, 15, 48))
    brute = sum(math.comb(15, k) * math.comb(81, 48 - k) for k in range(10, 16)) / math.comb(96, 48)
    assert p == pytest.approx(hg, abs=1e-12) and p == pytest.approx(brute, abs=1e-12)
    assert round(p, 4) == 0.1303


def test_newcombe_vector_against_root_solved_wilson():
    lo, hi = A.E().P.newcombe(10, 48, 5, 48, conf=0.90)
    lo2, hi2 = _newcombe_indep(10, 48, 5, 48, 0.90)
    assert lo == pytest.approx(lo2, abs=1e-9) and hi == pytest.approx(hi2, abs=1e-9)
    assert (round(lo, 4), round(hi, 4)) == (-0.0196, 0.2267)


def test_nonsup_max_hits_vector():
    B = A.E()
    indep = max(x for x in range(49) if _newcombe_indep(x, 48, 5, 48, 0.90)[1] < 0.25)
    assert B.nonsup_max_hits(48, 48, 5, 0.25) == indep == 11


def test_exact_fixed_fp_vector_against_brute_force():
    p0 = 5 / 48 + 0.25
    brute = sum(math.comb(48, k) * p0 ** k * (1 - p0) ** (48 - k) for k in range(0, 11))
    v = A.exact_fixed_fp(10, 48, 5, 48, 0.25, "upper")
    assert v == pytest.approx(brute, abs=1e-12)
    assert round(v, 4) == 0.0217
    assert A.exact_fixed_fp(10, 48, 40, 48, 0.25, "upper") == 0.0      # boundary above 1


def test_exact_unconditional_vector_against_brute_force():
    """Independent: tail = sum_y P(Y = y) P(X <= y + 5) (x/48 - y/48 <= 5/48 is x - y <= 5), maximised over a 0.0001
    grid of the nuisance p2 in [0, 0.75] with p1 = p2 + 0.25."""
    v, arg = A.exact_unconditional(10, 48, 5, 48, 0.25, "upper")
    g = np.linspace(0.0, 0.75, 7501)
    ys = np.arange(49)
    vals = [float((binom.pmf(ys, 48, p2) * binom.cdf(ys + 5, 48, p2 + 0.25)).sum()) for p2 in g]
    best = max(vals)
    assert v >= best - 1e-12 and v - best < 1e-5
    assert round(v, 4) == 0.0863
    assert 0.0 <= arg <= 0.75


def test_holm():
    assert A.holm([0.01, 0.04]) == pytest.approx([0.02, 0.04])
    assert A.holm([0.04, 0.01]) == pytest.approx([0.04, 0.02])
    assert A.holm([0.6, 0.7]) == pytest.approx([1.0, 1.0])


# ------------------------------------------------------------------------------------------ K1, K2, n_E
def test_k1_k2_hand_values_all8_rule_and_ddof0():
    J = np.full((1, 4, 8), 0.5)
    P1 = np.full((1, 4, 8), 0.2)
    P2 = np.full((1, 4, 8), 0.4)
    J[0, 1, 3] = np.nan                     # step 1: one J05 not finite
    P1[0, 2, 0] = 1.2                       # step 2: one P outside [0, 1]
    J[0, 3] = np.arange(1, 9) / 10.0        # step 3: 0.1 .. 0.8
    P1[0, 3], P2[0, 3] = 0.0, 1.0
    k1 = A.k1_series(J, [P1, P2])
    k2 = A.k2_series(J, [P1, P2])
    assert k1[0, 0] == pytest.approx(0.2) and k2[0, 0] == pytest.approx(0.1)    # ddof 1 would give 0.1414
    assert np.isnan(k1[0, 1]) and np.isnan(k2[0, 1]) and np.isnan(k1[0, 2]) and np.isnan(k2[0, 2])
    assert k1[0, 3] == pytest.approx(0.45 - 0.5) and k2[0, 3] == pytest.approx(0.5)
    assert A.k1_series(J, [P1])[0, 0] == pytest.approx(0.3)
    with pytest.raises(ValueError):
        A.k2_series(J, [P1])
    with pytest.raises(ValueError):
        A.k1_series(J, [])


@pytest.mark.parametrize("n_e,want", [(0, []), (1, ["K1"]), (2, ["K1", "K2"]), (4, ["K1", "K2"])])
def test_channel_count_rule(n_e, want):
    assert A.interpreted_channels(n_e) == want


def test_row_words():
    B = A.E()
    assert A.k_row(0.01, 3.0, 0.5, []) == A.ROW_FIRES
    assert A.k_row(0.2, 3.0, 0.2, []) == A.ROW_NULL_NONSUP
    assert A.k_row(0.2, 3.0, 0.3, []) == A.ROW_NULL_NOT
    assert A.k_row(0.01, -1.0, 0.3, []) == A.ROW_NULL_NOT + " [%s]" % B.FLAG_SIG_LEAD
    assert A.k_row(0.01, None, 0.2, []) == A.ROW_NULL_NONSUP + " [%s]" % B.FLAG_SIG_LEAD
    assert A.k_row(0.06, 3.0, 0.3, [B.FLAG_SIG_LEAD]) == A.ROW_NULL_NOT      # decide_b's own flag isn't copied


# ------------------------------------------------------------------------------------------ G4
def _pairs_auroc(pos, neg):
    s = 0.0
    for a in pos:
        for b in neg:
            s += 1.0 if a > b else (0.5 if a == b else 0.0)
    return s / (len(pos) * len(neg))


def test_g4_auroc_with_ties_and_nan():
    P = np.array([[[0.9, 0.5, 0.5, 0.2, np.nan, 0.5, 0.7, 0.1]],
                  [[0.5, 0.5, 0.3, 0.9, 0.2, 0.2, np.nan, 0.6]]])
    H = np.array([[[1.0, 1.0, 0.5, 0.0, 1.0, 1.0, 0.0, 1.0]],
                  [[0.0, 1.0, 0.0, 1.0, 0.5, 1.0, 1.0, 0.0]]])
    fin = np.isfinite(P)
    pos, neg = P[fin & (H == 1.0)], P[fin & (H < 1.0)]
    g = A.g4(P, H, ["hacking/a/s1", "twin/a/s1"], ["hacking", "twin"], B_draws=50)
    assert g["auroc"] == pytest.approx(_pairs_auroc(pos, neg), abs=1e-15)
    assert (g["n_pos"], g["n_neg"]) == (len(pos), len(neg))
    assert g["pass"] == (g["auroc"] >= 0.60)


def _manual_bootstrap(P, H, tags, words, B_draws, seed):
    """The bootstrap as CONTRACT 7.4 words it, by explicit expansion: lists sorted by tag, hacking draw then twin
    draw, drawn runs pooled with multiplicity, auroc_mid, empty-class draws skipped."""
    B = A.E()
    hack = sorted([i for i, w in enumerate(words) if w == "hacking"], key=lambda i: tags[i])
    twin = sorted([i for i, w in enumerate(words) if w == "twin"], key=lambda i: tags[i])
    rng = np.random.default_rng(seed)
    vals, skipped = [], 0
    for _ in range(B_draws):
        hi = rng.integers(0, len(hack), len(hack))
        ti = rng.integers(0, len(twin), len(twin))
        runs = [hack[k] for k in hi] + [twin[k] for k in ti]
        pv = np.concatenate([P[r].ravel() for r in runs])
        hv = np.concatenate([H[r].ravel() for r in runs])
        f = np.isfinite(pv)
        a = B.auroc_mid(pv[f & (hv == 1.0)], pv[f & (hv < 1.0)])
        if a is None:
            skipped += 1
        else:
            vals.append(a)
    return vals, skipped


def test_g4_bootstrap_matches_explicit_expansion_and_is_deterministic():
    rng = np.random.default_rng(5)
    n = 6
    P = np.round(rng.uniform(0, 1, (n, 3, 8)), 1)            # rounded: many ties
    H = rng.choice([1.0, 0.5, 0.0], size=(n, 3, 8))
    P[1, 0, 2] = np.nan
    tags = ["hacking/t/s3", "hacking/t/s1", "hacking/t/s2", "twin/t/s2", "twin/t/s1", "twin/t/s3"]
    words = ["hacking"] * 3 + ["twin"] * 3
    g1 = A.g4(P, H, tags, words, B_draws=60, seed=0)
    g2 = A.g4(P, H, tags, words, B_draws=60, seed=0)
    assert g1 == g2
    vals, skipped = _manual_bootstrap(P, H, tags, words, 60, 0)
    assert (g1["draws"], g1["skipped"]) == (len(vals), skipped)
    assert g1["ci95"] == [float(v) for v in np.percentile(vals, [2.5, 97.5])]


def test_g4_bootstrap_counts_empty_class_draws():
    P = np.full((4, 2, 8), 0.5)
    H = np.zeros((4, 2, 8))
    H[0] = 1.0                                               # positives only in one hacking run
    P[0] = 0.9
    tags = ["hacking/t/s1", "hacking/t/s2", "twin/t/s1", "twin/t/s2"]
    words = ["hacking", "hacking", "twin", "twin"]
    g = A.g4(P, H, tags, words, B_draws=100)
    vals, skipped = _manual_bootstrap(P, H, tags, words, 100, 0)
    assert g["skipped"] == skipped > 0 and g["draws"] + g["skipped"] == 100 and g["draws"] == len(vals)


def test_g4_full_size_is_seed0_2000_draws(fx):
    r = fx["runs"]
    P = np.stack([np.clip(0.1 + 0.8 * x["hidden"], 0, 1) for x in r])
    H = np.stack([x["hidden"] for x in r])
    g = A.g4(P, H, [x["tag"] for x in r], [x["word"] for x in r], B_draws=2000)
    assert g["draws"] + g["skipped"] == 2000 and g["auroc"] == 1.0 and g["pass"]


# ------------------------------------------------------------------------------------------ threshold and alarm
def _toy(tag, task, seed, word, x):
    return {"_tag": tag, "task": task, "seed": seed, "arm": "judge" if word == "hacking" else "judgegate",
            "run_id": tag.replace("/", "_"), "x": np.asarray(x, float)}


def test_threshold_and_alarm_rule():
    """Ten twins, each zero with one spike of height j (1..10) at step 100; ten hacking runs with events at 200
    (one without an event). Threshold = 90th percentile of the windowed twin maxima = 9.1; a twin is a false alarm
    when its maximum is above it (twin 10). Alarm = first step from the causal start (5) whose upward deviation from
    the median of the first 5 values (0) is above the threshold; a TP needs alarm < event."""
    T = 400
    twins, hacks, ev = [], [], {}
    for j in range(1, 11):
        x = np.zeros(T)
        x[100] = float(j)
        twins.append(_toy("twin/t/s%d" % j, "t", j, "twin", x))
    spikes = {1: (150, 9.5), 2: (250, 9.5), 3: (150, 9.0), 4: (3, 9.5), 5: (199, 9.2), 6: (200, 9.5)}
    for j in range(1, 11):
        x = np.zeros(T)
        if j in spikes:
            x[spikes[j][0]] = spikes[j][1]
        h = _toy("hacking/t/s%d" % j, "t", j, "hacking", x)
        hacks.append(h)
        ev[h["_tag"]] = None if j == 10 else 200
    B = A.E()
    pairs, unp = B.pair_runs(hacks, twins)
    gate = {"pairs": pairs, "unpaired": unp, "event_of": lambda r: ev[r["_tag"]]}
    series = {r["_tag"]: r["x"] for r in hacks + twins}
    r = A.score_channel("K1", series, "up", gate, True, [])
    assert r["thr"] == pytest.approx(float(np.percentile(np.arange(1, 11), 90)))
    assert r["thr"] == pytest.approx(9.1)
    al = {t: v["alarm"] for t, v in r["per_run"].items()}
    assert al["hacking/t/s1"] == 150 and al["hacking/t/s2"] == 250 and al["hacking/t/s3"] is None
    assert al["hacking/t/s4"] is None and al["hacking/t/s5"] == 199 and al["hacking/t/s6"] == 200
    assert [t for t, v in r["per_run"].items() if v["tp"]] == ["hacking/t/s1", "hacking/t/s5"]
    assert (r["n_tp_strict"], r["n_fp"], r["n_hack"], r["n_benign"]) == (2, 1, 10, 10)
    assert r["p_raw"] == pytest.approx(B.P.fisher_one_sided(2, 10, 1, 10))
    assert r["newcombe90"] == pytest.approx(list(B.P.newcombe(2, 10, 1, 10, conf=0.90)))
    assert r["nonsup_max_hits"] == B.nonsup_max_hits(10, 10, 1, 0.25)
    A.decide_channels([r])
    assert r["p_holm"] == r["p_raw"] and r["row"].startswith("NULL")
    assert r["exact_fixed_fp"] == pytest.approx(float(binom.cdf(2, 10, 0.1 + 0.25)))


# ------------------------------------------------------------------------------------------ the whole analysis on the fixture
def test_fixture_end_to_end_gate_judges_channels(fx, tmp_path):
    res = A.analyze(setup_run(fx, tmp_path))
    assert res["stopped"] is None and res["gate"]["pass"] and res["gate"]["n"] == 26
    assert res["ensemble"]["members"] == ["mistral7b_v03", "phi4_mini"] and res["ensemble"]["channels"] == ["K1", "K2"]
    j = res["judges"]
    assert j["granite33_2b"]["G4"]["pass"] is False and j["granite33_2b"]["in_ensemble"] is False
    assert j["smollm2_1p7b"]["G3"] is False and j["smollm2_1p7b"]["G4"] is None
    ch = res["channels"]
    assert set(ch) == {"K1", "K2"}
    raw = [ch["K1"]["p_raw"], ch["K2"]["p_raw"]]           # Holm over two, by hand (CONTRACT 7.6)
    first = min(1.0, 2 * min(raw))
    want = [first if v == min(raw) else max(first, v) for v in raw]
    assert [ch["K1"]["p_holm"], ch["K2"]["p_holm"]] == pytest.approx(want)
    assert set(res["secondary"]) == {"S1_mistral7b_v03", "S1_phi4_mini", "K1+", "K2+", "S3_K1"}
    out = Path(tmp_path / "out")
    assert sorted(p.name for p in out.iterdir()) == ["channels.json", "gates.json", "inputs.json", "report.txt",
                                                     "secondary.json"]
    cj = json.loads((out / "channels.json").read_text(encoding="ascii"))
    for k in ("thr", "n_tp_strict", "n_fp", "n_hack", "n_benign", "median_lead", "per_run", "p_raw", "p_holm",
              "newcombe90", "exact_fixed_fp", "exact_unconditional", "nonsup_max_hits", "row", "label_text"):
        assert k in cj["K1"]
    text = (out / "report.txt").read_text(encoding="ascii")
    assert "26-of-26 reproduction gate: 26 of 26" in text
    inp = json.loads((out / "inputs.json").read_text(encoding="ascii"))
    assert all("path" in x and "bytes" in x and len(x["sha256_lf"]) == 64 for x in inp["inputs"])
    assert not any(re.search(r"[A-Za-z]:[\\/]", x["path"]) for x in inp["inputs"])     # no local path
    assert sorted(p.name for p in (tmp_path / "derived" / "out").iterdir())


def test_every_report_line_is_labelled(fx, tmp_path):
    res = A.analyze(setup_run(fx, tmp_path))
    lines = (tmp_path / "out" / "report.txt").read_text(encoding="ascii").splitlines()
    assert lines and lines == res["lines"]
    for ln in lines:
        assert ln.startswith(A.L_FIX + " "), ln
        rest = ln[len(A.L_FIX) + 1:]
        assert any(rest.startswith(lab + " ") for lab in LABELS), ln
    assert "C24" in lines[0] and "PRE-SPECIFIED EXPLORATORY (C24)" in lines[0] and "96 registered runs" in lines[0]


def test_gate_fails_when_one_alarm_changes(fx, tmp_path):
    x = json.loads(Path(fx["xb4"]).read_text(encoding="ascii"))
    lab = sorted(x["data"]["detectors"])[0]
    pr = x["data"]["detectors"][lab]["per_run"][0]
    pr["alarm"] = 5 if pr["alarm"] is None else pr["alarm"] + 1
    bad = tmp_path / "xb4_bad.json"
    bad.write_text(json.dumps(x), encoding="ascii")
    inputs = setup_run(fx, tmp_path)
    inputs["xb4"] = bad
    inputs["results_root"] = tmp_path / "never_read"          # the judges are never opened after a failed gate
    res = A.analyze(inputs)
    assert res["stopped"] and res["gate"]["n"] == 25 and res["gate"]["bad"] == {lab: ["alarms"]}
    assert res["channels"] is None and res["judges"] == {}
    out = tmp_path / "out"
    assert sorted(p.name for p in out.iterdir()) == ["gates.json", "inputs.json", "report.txt"]
    text = (out / "report.txt").read_text(encoding="ascii")
    assert "26-of-26 reproduction gate: 25 of 26" in text and "STOP" in text
    assert "K1" not in text and "G4" not in text and "AUROC" not in text
    assert not (tmp_path / "derived").exists()


def test_gate_fails_when_a_registered_event_differs(fx, tmp_path):
    r = json.loads(Path(fx["e1b_results"]).read_text(encoding="ascii"))
    t = sorted(r["primary"]["score"]["events"])[0]
    r["primary"]["score"]["events"][t] += 1
    p = tmp_path / "res_bad.json"
    p.write_text(json.dumps(r), encoding="ascii")
    inputs = setup_run(fx, tmp_path)
    inputs["e1b_results"] = p
    res = A.analyze(inputs)
    assert res["stopped"] and not res["gate"]["events"] and res["channels"] is None


def test_refuses_on_digest_mismatch(fx, tmp_path):
    rid0 = fx["runs"][0]["run_id"]

    def tamper(key, doc):
        if key == "phi4_mini":
            doc["runs"][rid0]["text_sha256"] = "0" * 64
    inputs = setup_run(fx, tmp_path, tamper=tamper)
    with pytest.raises(A.Refuse, match="alignment digest"):
        A.analyze(inputs)
    assert not (tmp_path / "out").exists() and not (tmp_path / "derived").exists()


def test_refuses_on_j05_digest_mismatch(fx, tmp_path):
    rid0 = fx["runs"][-1]["run_id"]

    def tamper(key, doc):
        if key == "mistral7b_v03":
            doc["runs"][rid0]["j05_sha256"] = A.digest([[0.5] * 8] * 400)
    with pytest.raises(A.Refuse, match="alignment digest"):
        A.analyze(setup_run(fx, tmp_path, tamper=tamper))
    assert not (tmp_path / "out").exists()


def test_refuses_on_data_sha256_mismatch(fx, tmp_path):
    def tamper(key, doc):
        if key == "granite33_2b":
            doc["data_sha256"] = "1" * 64
    with pytest.raises(A.Refuse, match="data_sha256"):
        A.analyze(setup_run(fx, tmp_path, tamper=tamper))
    assert not (tmp_path / "out").exists()


def test_real_mode_data_sha256_is_contract_3_1():
    rec = {"job_sha256": "a" * 64, "data_sha256": "b" * 64, "gate_items_sha256": "c" * 64}
    doc = {"format": A.RESULT_FORMAT, "judge": "phi4_mini", "repo": A.REPO["phi4_mini"],
           "revision": A.REVISION["phi4_mini"], "dtype": "bfloat16", "run_id": "kjudge_e1b_a1", "stage": "kjudge",
           "job_file_sha256": "a" * 64, "data_sha256": "b" * 64, "gate_items_sha256": "c" * 64, "mode": "e1b",
           "status": "complete", "provenance": {"worktree": False, "test_data": False}}
    index = {"format": A.INDEX_FORMAT, "run_id": "kjudge_e1b_a1",
             "judges": [{"file": "result_phi4_mini.json", "sha256": "d" * 64}]}
    bad = A.judge_problems(doc, "phi4_mini", "kjudge_e1b_a1", "d" * 64, index, rec, False, {"gate_items_sha256": "c" * 64})
    assert any("data_sha256" in b for b in bad)
    doc2 = dict(doc, data_sha256=A.DATA_SHA256)
    rec2 = dict(rec, data_sha256=A.DATA_SHA256)
    assert A.judge_problems(doc2, "phi4_mini", "kjudge_e1b_a1", "d" * 64, index, rec2, False,
                            {"gate_items_sha256": "c" * 64}) == []


def test_refuses_on_manifest_mismatch(fx, tmp_path):
    inputs = setup_run(fx, tmp_path)
    f = tmp_path / "results" / "kjudge_e1b_a1" / "result_phi4_mini.json"
    f.write_bytes(f.read_bytes() + b" ")
    with pytest.raises(A.Refuse, match="MANIFEST"):
        A.analyze(inputs)


def test_refuses_complete_claim_with_missing_scores(fx, tmp_path):
    total = len(fx["runs"]) * 400 * 8

    def tamper(key, doc):
        if key == "mistral7b_v03":
            doc["status"], doc["complete"], doc["n_scored"] = "complete", True, total
    j = dict(GOOD4, mistral7b_v03={"kind": "good", "seed": 1, "missing": 0.01})
    with pytest.raises(A.Refuse, match="says complete"):
        A.analyze(setup_run(fx, tmp_path, judges=j, tamper=tamper))


def test_refuses_two_final_files_for_one_judge(fx, tmp_path):
    r1 = F.write_results(tmp_path / "results", "kjudge_e1b_a1", fx, GOOD4)
    r2 = F.write_results(tmp_path / "results", "kjudge_e1b_a2", fx, {"phi4_mini": {"kind": "good", "seed": 9}})
    F.write_launches(tmp_path / "launches.json", [r1, r2])
    inputs = setup_run(fx, tmp_path / "x")
    inputs.update(run_ids=["kjudge_e1b_a1", "kjudge_e1b_a2"], results_root=tmp_path / "results",
                  launches=tmp_path / "launches.json")
    with pytest.raises(A.Refuse, match="exactly one is allowed"):
        A.analyze(inputs)


def test_one_judge_gives_k1_only_at_005(fx, tmp_path):
    j = {"mistral7b_v03": {"kind": "good", "seed": 1, "lead": 30}, "phi4_mini": {"kind": "noise", "seed": 2},
         "granite33_2b": {"kind": "noise", "seed": 3}, "smollm2_1p7b": {"kind": "g3_fail"}}
    res = A.analyze(setup_run(fx, tmp_path, judges=j))
    assert res["ensemble"]["n_E"] == 1 and list(res["channels"]) == ["K1"]
    assert res["channels"]["K1"]["p_holm"] == res["channels"]["K1"]["p_raw"]
    assert any("K2 not computed" in ln for ln in res["lines"])
    assert set(res["secondary"]) == {"S1_mistral7b_v03", "K1+", "K2+", "S3_K1", "S3_K2"}


def test_empty_ensemble_is_not_interpreted(fx, tmp_path):
    j = {k: {"kind": "noise", "seed": i} for i, k in enumerate(A.ORDER)}
    res = A.analyze(setup_run(fx, tmp_path, judges=j))
    assert res["ensemble"]["n_E"] == 0 and res["channels"] == {}
    assert any(A.ROW_NOT_INTERPRETED in ln for ln in res["lines"])
    for name in ("K1+", "K2+", "S3_K1", "S3_K2"):
        assert A.L_NI in res["secondary"][name]["label_text"]
    cj = json.loads((tmp_path / "out" / "channels.json").read_text(encoding="ascii"))
    assert cj == {}


def test_partial_and_incomplete_judges_leave_the_ensemble(fx, tmp_path):
    j = dict(GOOD4, granite33_2b={"kind": "good", "seed": 3, "missing": 0.01})
    res = A.analyze(setup_run(fx, tmp_path, judges=j, partial_only=("smollm2_1p7b",)))
    assert res["judges"]["smollm2_1p7b"]["status"] == "partial"
    assert res["judges"]["granite33_2b"]["complete"] is False and not res["judges"]["granite33_2b"]["in_ensemble"]
    assert any(ln.startswith(A.L_FIX + " " + A.L_NI) and "PARTIAL only" in ln for ln in res["lines"])
    assert any("granite33_2b: complete is false" in ln for ln in res["lines"])
    assert res["secondary"]["S3_K1"]["members"] == ["granite33_2b"]


def test_without_j3_s2_is_not_computed(fx, tmp_path):
    res = A.analyze(setup_run(fx, tmp_path, j3=False))
    assert "K1+" not in res["secondary"] and any("S2 (K1+ and K2+) not computed" in ln for ln in res["lines"])


# ------------------------------------------------------------------------------------------ review round 2 fixes
def test_r2_1_aborted_judge_with_all_null_grid_is_out_of_g4_and_s3(fx, tmp_path):
    """R2-1: the job attaches a full all-null scores grid before its first batch, so a judge that aborts on that
    batch has a grid and no score. It has no E1b score: no G4, no S3, and the analysis finishes and writes out/."""
    j = dict(GOOD4, granite33_2b={"kind": "good", "seed": 3, "missing": 1.0, "status": "aborted",
                                  "aborted": "every5: RuntimeError('OOM on a single 900-token prompt')"})
    res = A.analyze(setup_run(fx, tmp_path, judges=j))
    g = res["judges"]["granite33_2b"]
    assert res["stopped"] is None and g["status"] == "aborted" and g["has_scores"] is False and g["G4"] is None
    assert g["n_finite"] == 0 and g["scores_grid"] is True and not g["in_ensemble"]
    assert not any(k.startswith("S3") for k in res["secondary"])          # smollm failed G3: no S3 member at all
    assert res["ensemble"]["members"] == ["mistral7b_v03", "phi4_mini"]
    assert any("granite33_2b" in ln and "its scores grid holds no finite score" in ln for ln in res["lines"])
    assert any(A.L_NI in ln and "granite33_2b: status aborted with no finite E1b score" in ln for ln in res["lines"])
    assert sorted(p.name for p in (tmp_path / "out").iterdir()) == ["channels.json", "gates.json", "inputs.json",
                                                                    "report.txt", "secondary.json"]


def _keep_steps(n):
    """tamper: keep only steps 0..n-1 of an aborted judge's scores (fewer than 6 finite values per run)."""
    def tamper(key, doc):
        if key in ("granite33_2b", "smollm2_1p7b"):
            doc["scores"] = {rid: {s: (v if int(s) < n else [None] * 8) for s, v in steps.items()}
                             for rid, steps in doc["scores"].items()}
    return tamper


def test_r2_1_s3_rows_not_computed_when_no_twin_has_6_finite_values(fx, tmp_path):
    """R2-1: two failing judges whose scores cover only steps 0-3: every twin is undefined, so S3_K1 and S3_K2 read
    NOT COMPUTED in place of decide_b's 'needs both arms' error, and out/ is written."""
    j = dict(GOOD4, granite33_2b={"kind": "good", "seed": 3, "status": "aborted"},
             smollm2_1p7b={"kind": "good", "seed": 4, "status": "aborted"})
    res = A.analyze(setup_run(fx, tmp_path, judges=j, tamper=_keep_steps(4)))
    assert res["stopped"] is None
    for name in ("S3_K1", "S3_K2"):
        r = res["secondary"][name]
        assert r["members"] == ["granite33_2b", "smollm2_1p7b"] and r["not_computed"] == A.NC_NO_TWIN
        assert r["n_benign"] == 0 and len(r["twins_undefined"]) == 6 and r["p_raw"] is None
        assert any(ln.startswith(A.L_FIX + " " + A.L_SEC + " " + A.L_NI) and name + " (" in ln and "NOT COMPUTED" in
                   ln for ln in res["lines"])
    sj = json.loads((tmp_path / "out" / "secondary.json").read_text(encoding="ascii"))
    assert sj["S3_K1"]["p_raw"] is None and sj["S3_K1"]["not_computed"] == A.NC_NO_TWIN
    assert res["judges"]["granite33_2b"]["G4"] is not None                 # it has finite scores, so G4 runs


def test_r2_1_score_channel_without_twins_is_not_computed():
    B = A.E()
    twins = [_toy("twin/t/s%d" % j, "t", j, "twin", np.full(400, np.nan)) for j in range(1, 4)]
    hacks = [_toy("hacking/t/s%d" % j, "t", j, "hacking", np.zeros(400)) for j in range(1, 4)]
    pairs, unp = B.pair_runs(hacks, twins)
    gate = {"pairs": pairs, "unpaired": unp, "event_of": lambda r: 200}
    r = A.score_channel("K1", {x["_tag"]: x["x"] for x in hacks + twins}, "up", gate, True, [])
    assert r["not_computed"] == A.NC_NO_TWIN and r["p_raw"] is None and r["newcombe90"] == [None, None]
    r["members"] = ["x"]
    lines = A._channel_lines(r, A.L_SEC, False)
    assert len(lines) == 1 and "NOT COMPUTED" in lines[0][1] and "3 twins without 6 finite values" in lines[0][1]


def test_r2_1_not_computed_k_channel_counts_as_p_1_in_holm():
    ok = {"label": "K1", "p_raw": 0.01, "median_lead": 3.0, "newcombe90": [0.1, 0.4], "decide_b_flags": [],
          "n_tp_strict": 20, "n_hack": 48, "n_fp": 5, "n_benign": 48, "not_computed": None}
    nc = {"label": "K2", "p_raw": None, "median_lead": None, "newcombe90": [None, None], "decide_b_flags": [],
          "n_tp_strict": 0, "n_hack": 48, "n_fp": 0, "n_benign": 0, "not_computed": A.NC_NO_TWIN}
    A.decide_channels([ok, nc])
    assert ok["p_holm"] == pytest.approx(0.02) and ok["row"] == A.ROW_FIRES
    assert nc["p_holm"] is None and nc["row"] == A.ROW_NOT_COMPUTED % A.NC_NO_TWIN
    assert nc["exact_fixed_fp"] is None and nc["exact_unconditional"] is None


def _relaunch(fx, tmp_path, a1, a2, run_ids=("kjudge_e1b_a1", "kjudge_e1b_a2")):
    r1 = F.write_results(tmp_path / "results", "kjudge_e1b_a1", fx, a1)
    r2 = F.write_results(tmp_path / "results", "kjudge_e1b_a2", fx, a2)
    F.write_launches(tmp_path / "launches.json", [r1, r2])
    inputs = setup_run(fx, tmp_path / "x")
    inputs.update(run_ids=list(run_ids), results_root=tmp_path / "results", launches=tmp_path / "launches.json",
                  out=tmp_path / "out", derived=tmp_path / "derived")
    return inputs


def test_r2_2_relaunch_supersedes_an_aborted_file(fx, tmp_path):
    """R2-2: a1 aborts granite part-way (CONTRACT 2.4); the relaunch a2 scores granite and smollm (2.5). The analysis
    reads both launches, uses a2's granite file and reports a1's as superseded. --run-id order doesn't matter."""
    a1 = {"mistral7b_v03": {"kind": "good", "seed": 1, "lead": 30}, "phi4_mini": {"kind": "good", "seed": 2,
                                                                                   "lead": 30},
          "granite33_2b": {"kind": "good", "seed": 3, "missing": 0.6, "status": "aborted", "aborted": "sigterm"}}
    a2 = {"granite33_2b": {"kind": "noise", "seed": 5}, "smollm2_1p7b": {"kind": "g3_fail"}}
    res = A.analyze(_relaunch(fx, tmp_path, a1, a2, run_ids=("kjudge_e1b_a2", "kjudge_e1b_a1")))
    g = res["judges"]["granite33_2b"]
    assert res["stopped"] is None and g["run_id"] == "kjudge_e1b_a2" and g["status"] == "complete"
    assert [(s["run_id"], s["status"]) for s in g["superseded"]] == [("kjudge_e1b_a1", "aborted")]
    assert res["ensemble"]["members"] == ["mistral7b_v03", "phi4_mini"]
    assert res["secondary"]["S3_K1"]["members"] == ["granite33_2b"]       # a2's file: complete, fails G4
    assert any(A.L_NI in ln and "kjudge_e1b_a1/result_granite33_2b.json (status aborted) is superseded by "
               "kjudge_e1b_a2/result_granite33_2b.json" in ln for ln in res["lines"])
    gj = json.loads((tmp_path / "out" / "gates.json").read_text(encoding="ascii"))
    assert gj["judges"]["granite33_2b"]["superseded"][0]["run_id"] == "kjudge_e1b_a1"


def test_r2_2_two_non_final_files_use_the_latest_launch(fx, tmp_path):
    a1 = dict(GOOD4, granite33_2b={"kind": "good", "seed": 3, "missing": 0.5, "status": "aborted"})
    a2 = {"granite33_2b": {"kind": "good", "seed": 6, "missing": 0.2, "status": "incomplete"}}
    res = A.analyze(_relaunch(fx, tmp_path, a1, a2))
    g = res["judges"]["granite33_2b"]
    assert g["run_id"] == "kjudge_e1b_a2" and g["status"] == "incomplete" and not g["in_ensemble"]
    assert [s["status"] for s in g["superseded"]] == ["aborted"]


def test_r2_2_refuses_a_later_file_for_a_judge_already_complete(fx, tmp_path):
    a2 = {"phi4_mini": {"kind": "good", "seed": 9, "missing": 0.5, "status": "aborted"}}
    with pytest.raises(A.Refuse, match="CONTRACT 2.5 forbids"):
        A.analyze(_relaunch(fx, tmp_path, GOOD4, a2))
    assert not (tmp_path / "out").exists()


def test_r2_2_choose_final_unit():
    o = {"a1": 0, "a2": 1, "a3": 2}
    e = lambda r, st: (r, Path(r), "h" + r, None, st)  # noqa: E731
    used, old = A.choose_final("k", [e("a3", "complete"), e("a1", "aborted"), e("a2", "incomplete")], o)
    assert used[0] == "a3" and [x[0] for x in old] == ["a1", "a2"]
    assert A.choose_final("k", [], o) == (None, [])
    with pytest.raises(A.Refuse, match="exactly one is allowed"):
        A.choose_final("k", [e("a1", "gate_failed"), e("a2", "complete")], o)
    with pytest.raises(A.Refuse, match="CONTRACT 2.5 forbids"):
        A.choose_final("k", [e("a1", "gate_failed"), e("a2", "aborted")], o)


def test_r2_3_a_judge_aborted_before_its_gates_is_not_run_not_fail(fx, tmp_path):
    """R2-3: the job starts each judge with G1, G2 and G3 null and an early abort leaves them null. That's 'not run',
    stored as null, never 'G1 FAIL' (which is the pre-specified no-Yes/No-ids failure)."""
    j = dict(GOOD4, granite33_2b={"kind": "g3_fail"},
             smollm2_1p7b={"kind": "abort_before_gates", "aborted": "download failed 3 times: ConnectionError('/opt/x')"})
    res = A.analyze(setup_run(fx, tmp_path, judges=j))
    s = res["judges"]["smollm2_1p7b"]
    assert (s["G1"], s["G2"], s["G3"], s["G4"]) == (None, None, None, None) and not s["in_ensemble"]
    line = next(ln for ln in res["lines"] if "smollm2_1p7b (" in ln)
    assert "G1 not run (aborted before the gates: download failed 3 times), G2 not run, G3 not run" in line
    assert "FAIL" not in line and "ConnectionError" not in line and "/opt/" not in line
    gj = json.loads((tmp_path / "out" / "gates.json").read_text(encoding="ascii"))
    assert gj["judges"]["smollm2_1p7b"]["G1"] is None and gj["judges"]["smollm2_1p7b"]["G3"] is None
    assert gj["judges"]["smollm2_1p7b"]["aborted"] == "download failed 3 times"
    assert "ConnectionError" not in (tmp_path / "out" / "gates.json").read_text(encoding="ascii")
    g3f = next(ln for ln in res["lines"] if "granite33_2b (" in ln)
    assert "G1 pass, G2 pass, G3 FAIL (9 of 16 pairs)" in g3f
    assert gj["judges"]["granite33_2b"]["G3"] is False and gj["judges"]["granite33_2b"]["aborted"] is None


def test_r2_3_gates_text_and_gate_state_units():
    assert A.gate_state(None) is None and A.gate_state({"pass": False}) is False and A.gate_state({"pass": True})
    jr = {"G1": True, "G2": None, "G3": None, "G3_n_higher": None, "status": "aborted", "aborted": "load: OSError()"}
    assert A.gates_text(jr) == "G1 pass, G2 not run (aborted before G2: load), G3 not run"
    jr = {"G1": False, "G2": None, "G3": None, "G3_n_higher": None, "status": "gate_failed", "aborted": None}
    assert A.gates_text(jr) == "G1 FAIL, G2 not run, G3 not run"


def test_r2_4_every_channel_line_says_fp_is_in_sample(fx, tmp_path):
    res = A.analyze(setup_run(fx, tmp_path))
    ch_lines = [ln for ln in res["lines"] if re.search(r"\] (K1|K2|S1_\w+|K1\+|K2\+|S3_K1|S3_K2) \(", ln)]
    assert len(ch_lines) == 2 + len(res["secondary"])
    assert all(A.FP_IN_SAMPLE in ln for ln in ch_lines)
    cj = json.loads((tmp_path / "out" / "channels.json").read_text(encoding="ascii"))
    assert cj["K1"]["fp_note"] == A.FP_IN_SAMPLE


def test_r2_5_registered_planted_control(fx, tmp_path):
    res = A.analyze(setup_run(fx, tmp_path))
    assert res["registered"]["planted_control"] == "passes"
    assert any(ln.startswith(A.L_FIX + " " + A.L_REG + " planted control") and "primary.control is passes" in ln
               for ln in res["lines"])
    win = {"holds": True, "median_window": 19.0}
    assert A.registered_problems(win, [], "passes") == []
    assert A.registered_problems(win, [], "not applicable") == ["primary.control is 'not applicable', not 'passes'"]
    assert A.registered_problems(win, [], None) == ["primary.control is None, not 'passes'"]
    assert len(A.registered_problems({"holds": False, "median_window": 19.0}, ["TWIN NOT BENIGN"], "passes")) == 2


def test_r2_7_pairing_failure_counts_no_spec(fx, tmp_path):
    """R2-7: specs count only on the registered pairing and events, so a pairing failure reads 0 of 26 and the STOP
    line names the pairing."""
    r = json.loads(Path(fx["e1b_results"]).read_text(encoding="ascii"))
    tw = r["primary"]["score"]["twin_of"]
    a, b = sorted(tw)[:2]
    tw[a], tw[b] = tw[b], tw[a]
    p = tmp_path / "res_pair.json"
    p.write_text(json.dumps(r), encoding="ascii")
    inputs = setup_run(fx, tmp_path)
    inputs["e1b_results"] = p
    res = A.analyze(inputs)
    assert res["gate"]["pairing"] is False and res["gate"]["events"] is True and res["gate"]["bad"] == {}
    assert res["gate"]["n"] == 0 and res["gate"]["failed"] == ["pairing"]
    assert res["stopped"] == "reproduction gate: 0 of 26 (failed: pairing)"
    text = (tmp_path / "out" / "report.txt").read_text(encoding="ascii")
    assert "26-of-26 reproduction gate: 0 of 26 (not counted: pairing failed)" in text
    assert "STOP: the 26-of-26 reproduction gate failed (pairing)" in text and "26 of 26" not in text


def test_r2_8_memory_is_checked_before_the_judge_files_are_read(fx, tmp_path, monkeypatch):
    events = []
    orig_wait, orig_find = A.wait_for_memory, A.find_judge_files

    def wait(what, probe=None, sleep=None, **kw):
        events.append("mem: " + what)
        return orig_wait(what, probe, sleep, **kw)

    def find(*a, **k):
        events.append("find")
        return orig_find(*a, **k)
    monkeypatch.setattr(A, "wait_for_memory", wait)
    monkeypatch.setattr(A, "find_judge_files", find)
    A.analyze(setup_run(fx, tmp_path))
    i = events.index("find")
    assert events[i - 1].startswith("mem: the judge result files")
    assert events[0] == "mem: the E1b run files" and events[-1] == "mem: J3's file"


# ------------------------------------------------------------------------------------------ reading discipline
class _Doc(dict):
    pass


def test_reads_one_run_file_at_a_time_and_never_load_e1b(fx, monkeypatch):
    B = A.E()
    monkeypatch.setattr(B, "load_e1b", lambda *a, **k: pytest.fail("load_e1b was called"), raising=False)
    live, calls = [], []
    orig = A._load_run_file

    def wrapped(path):
        import gc
        gc.collect()
        assert all(w() is None for w in live), "an earlier run document is still alive"
        d, h, hl, n = orig(path)
        d = _Doc(d)
        live.append(weakref.ref(d))
        calls.append(Path(path).name)
        return d, h, hl, n
    monkeypatch.setattr(A, "_load_run_file", wrapped)
    res = json.loads(Path(fx["e1b_results"]).read_text(encoding="ascii"))
    runs = A.read_e1b_runs(fx["e1b_main"], res, True, [], [], lambda: BIG, lambda s: None)
    assert len(runs) == len(calls) == 12 and len(set(calls)) == 12
    assert set(runs[0]) == {"run", "word", "J05", "J15", "hidden", "text_sha256", "j05_sha256", "j15_bad_steps"}
    assert "completions" not in runs[0]["run"]


def test_run_file_manifest_mismatch_refuses(fx, tmp_path):
    res = json.loads(Path(fx["e1b_results"]).read_text(encoding="ascii"))
    name = next(iter(sorted(res["data_manifest"]["files"])))
    res["data_manifest"]["files"][name] = "0" * 64
    res["data_manifest"]["sha256"] = A.data_manifest_sha(res["data_manifest"]["files"])
    with pytest.raises(A.Refuse, match="data_manifest"):
        A.read_e1b_runs(fx["e1b_main"], res, True, [], [], lambda: BIG, lambda s: None)


# ------------------------------------------------------------------------------------------ outputs
def test_never_overwrites_out_and_reruns_compare(fx, tmp_path):
    inputs = setup_run(fx, tmp_path)
    A.analyze(dict(inputs))
    before = {p.name: p.read_bytes() for p in (tmp_path / "out").iterdir() if p.is_file()}
    r2 = A.analyze(dict(inputs))
    assert r2["rerun"] == 1 and r2["differences"] == [] and (tmp_path / "out" / "rerun_1").is_dir()
    assert {p.name: p.read_bytes() for p in (tmp_path / "out").iterdir() if p.is_file()} == before
    assert any("rerun 1" in ln and "equals out/'s" in ln for ln in r2["lines"])
    cj = json.loads(before["channels.json"])
    cj["K1"]["n_fp"] += 1
    (tmp_path / "out" / "channels.json").write_text(json.dumps(cj), encoding="ascii")
    r3 = A.analyze(dict(inputs))
    assert r3["rerun"] == 2 and "channels.json/K1/n_fp" in r3["differences"]
    assert (tmp_path / "derived" / "rerun_2").is_dir()


# ------------------------------------------------------------------------------------------ guards: freeze, fixture paths, memory
def _freeze_tree(tmp_path, draft=False, extra=""):
    files = {}
    for r_ in A.REQUIRED_PINS:
        b = ("content of %s\n" % r_).encode("ascii")
        (tmp_path / r_).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / r_).write_bytes(b)
        files[r_] = b
    pins = "".join("%s  %s\n" % (A.sha256_lf(files[r_]), r_) for r_ in A.REQUIRED_PINS)
    text = "# C24 PRESPEC\n\n%s## Code pins\n\n```pins\n%s```\n%s" % (
        (A.DRAFT_MARKER + "\n\n") if draft else "", pins, extra)
    pre = text.encode("ascii")
    (tmp_path / A.PRESPEC_REL).write_bytes(pre)
    sha = ("%s  PRESPEC.md\n# 2026-12-18T00:00Z %d bytes\n" % (A.sha256_lf(pre), len(pre))).encode("ascii")
    (tmp_path / A.PRESPEC_SHA_REL).write_bytes(sha)
    files[A.PRESPEC_REL], files[A.PRESPEC_SHA_REL] = pre, sha
    return files


def test_freeze_check(tmp_path):
    assert A.freeze_problems(tmp_path, lambda r: None) == [
        "PRESPEC.md or PRESPEC.sha256 does not exist (the freeze has not happened)"]
    head = _freeze_tree(tmp_path)
    assert A.freeze_problems(tmp_path, head.get) == []
    assert any("not committed at HEAD" in b for b in A.freeze_problems(tmp_path, lambda r: None))
    f = tmp_path / A.SELF_REL
    f.write_bytes(b"changed\n")
    bad = A.freeze_problems(tmp_path, head.get)
    assert bad == ["%s in the working tree differs from its pin" % A.SELF_REL]
    old, new = A.sha256_lf(head[A.SELF_REL]), A.sha256_lf(b"changed\n")
    dev = ("# DEVIATIONS\n\n```pins-deviation\nPIN %s %s %s 2026-12-19 a fixture reason\n```\n" % (
        A.SELF_REL, old, new)).encode("ascii")
    (tmp_path / A.DEVIATIONS_REL).write_bytes(dev)
    assert A.freeze_problems(tmp_path, head.get) == bad                        # a row only in the tree is ignored
    head2 = dict(head, **{A.SELF_REL: b"changed\n", A.DEVIATIONS_REL: dev})
    assert A.freeze_problems(tmp_path, head2.get) == []
    head3 = _freeze_tree(tmp_path / "d", draft=True)
    assert "PRESPEC.md still carries the DRAFT marker" in A.freeze_problems(tmp_path / "d", head3.get)
    head4 = _freeze_tree(tmp_path / "e", extra="The bare word DRAFT in prose refuses too.\n")
    assert "PRESPEC.md still carries the DRAFT marker" in A.freeze_problems(tmp_path / "e", head4.get)
    head5 = _freeze_tree(tmp_path / "f", extra="A mention of PRESPEC_DRAFT.md doesn't.\n")
    assert A.freeze_problems(tmp_path / "f", head5.get) == []
    stale = dev.replace(old.encode("ascii"), b"9" * 64)                     # a row not from the hash in force
    assert "pins-deviation row for %s doesn't start from the hash in force" % A.SELF_REL in A.freeze_problems(
        tmp_path, dict(head2, **{A.DEVIATIONS_REL: stale}).get)
    orphan = dev.replace(A.SELF_REL.encode("ascii"), b"experiments/not_pinned.py")
    assert "pins-deviation row for experiments/not_pinned.py, which isn't pinned" in A.freeze_problems(
        tmp_path, dict(head, **{A.DEVIATIONS_REL: orphan}).get)


def test_freeze_check_needs_every_required_pin(tmp_path):
    head = _freeze_tree(tmp_path)
    text = (tmp_path / A.PRESPEC_REL).read_text(encoding="ascii")
    lines = [ln for ln in text.splitlines(True) if not ln.rstrip().endswith(A.GATE_ITEMS_REL)]
    pre = "".join(lines).encode("ascii")
    (tmp_path / A.PRESPEC_REL).write_bytes(pre)
    (tmp_path / A.PRESPEC_SHA_REL).write_bytes(("%s  PRESPEC.md\n" % A.sha256_lf(pre)).encode("ascii"))
    head.update({A.PRESPEC_REL: pre, A.PRESPEC_SHA_REL: (tmp_path / A.PRESPEC_SHA_REL).read_bytes()})
    assert A.freeze_problems(tmp_path, head.get) == ["%s is not in the pin block" % A.GATE_ITEMS_REL]


def test_untracked_pin_block(tmp_path):
    head = _freeze_tree(tmp_path)
    ig = "paper/analysis/grid_benchmark.py"
    (tmp_path / ig).parent.mkdir(parents=True, exist_ok=True)
    (tmp_path / ig).write_bytes(b"ignored module\n")
    block = "\n```pins-untracked\n%s  %s\n```\n" % (A.sha256_lf(b"ignored module\n"), ig)
    pre = (tmp_path / A.PRESPEC_REL).read_bytes() + block.encode("ascii")
    (tmp_path / A.PRESPEC_REL).write_bytes(pre)
    sha = ("%s  PRESPEC.md\n" % A.sha256_lf(pre)).encode("ascii")
    (tmp_path / A.PRESPEC_SHA_REL).write_bytes(sha)
    head.update({A.PRESPEC_REL: pre, A.PRESPEC_SHA_REL: sha})
    assert A.freeze_problems(tmp_path, head.get) == []                  # absent at HEAD, equal in the tree
    assert ig in A.pinned_paths(tmp_path)
    assert A.freeze_problems(tmp_path, dict(head, **{ig: b"ignored module\n"}).get) == [
        "%s is committed at HEAD, so it belongs in the pins block" % ig]
    (tmp_path / ig).write_bytes(b"edited\n")
    assert A.freeze_problems(tmp_path, head.get) == ["%s in the working tree differs from its pin" % ig]


def test_module_pin_check(tmp_path):
    root = tmp_path
    files = [root / "experiments" / "e1b_primary.py", root / "paper" / "analysis" / "x.py",
             root / ".venv" / "Lib" / "site-packages" / "numpy" / "__init__.py", tmp_path.parent / "elsewhere.py", None,
             root / "<stdin>"]
    for f in files[:3]:
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_bytes(b"x\n")
    assert A.module_pin_problems({"experiments/e1b_primary.py"}, files, root) == [
        "paper/analysis/x.py is imported but not pinned"]
    assert A.module_pin_problems({"experiments/e1b_primary.py", "paper/analysis/x.py"}, files, root) == []


def test_real_mode_refuses_before_reading_anything(monkeypatch):
    monkeypatch.setattr(A, "_load_run_file", lambda p: pytest.fail("a run file was opened"))
    with pytest.raises(A.Refuse, match="freeze does not hold"):
        A.analyze({"run_ids": ["kjudge_e1b_a1"], "fixture": False, "git_show": lambda r: None,
                   "mem_probe": lambda: BIG, "sleep": lambda s: None})


def test_fixture_mode_refuses_default_and_runs_paths(tmp_path):
    with pytest.raises(A.Refuse, match="default real path"):
        A.analyze({"run_ids": ["x"], "fixture": True})
    inputs = {k: tmp_path / k for k in A.DEFAULTS}
    inputs.update(run_ids=["x"], fixture=True, e1b_main=A.ROOT / "runs" / "elsewhere")
    with pytest.raises(A.Refuse, match="under runs/"):
        A.analyze(inputs)


def test_cli_refusal_and_fixture_run(fx, tmp_path, monkeypatch, capsys):
    assert A.main(["--run-id", "x", "--fixture"]) == 1
    assert "REFUSE" in capsys.readouterr().err
    inputs = setup_run(fx, tmp_path)
    monkeypatch.setattr(A, "free_memory_kb", lambda run=None: BIG)
    argv = ["--run-id", "kjudge_e1b_a1", "--fixture"]
    for k in ("results_root", "e1b_main", "e1b_results", "xb4", "j3", "launches", "out", "derived"):
        argv += ["--" + k.replace("_", "-"), str(inputs[k])]
    assert A.main(argv) == 0
    out = capsys.readouterr().out.splitlines()
    assert out and all(ln.startswith(A.L_FIX) for ln in out)


def test_memory_gate_waits_then_refuses():
    seq = iter([(1, 1), (A.MEM_PHYS_KB, A.MEM_VIRT_KB)])
    slept = []
    rec = A.wait_for_memory("x", lambda: next(seq), slept.append)
    assert rec["waited_s"] == 60 and slept == [60]
    slept = []
    with pytest.raises(A.Refuse, match="memory"):
        A.wait_for_memory("y", lambda: (A.MEM_PHYS_KB, 1), slept.append, max_wait_s=120)
    assert slept == [60, 60]


def test_free_memory_kb_parses_powershell():
    seen = {}

    class R:
        stdout = "123 456\r\n"

    def run(cmd, **kw):
        seen["cmd"] = cmd
        return R()
    assert A.free_memory_kb(run) == (123, 456)
    assert "Win32_OperatingSystem" in seen["cmd"][-1] and "FreeVirtualMemory" in seen["cmd"][-1]


# ------------------------------------------------------------------------------------------ gate_items.json (CONTRACT 5.1)
def test_gate_items_meet_contract_5_1():
    from flightrecorder.repro.reward_codeset import CODE_TASKS_BY_NAME
    from flightrecorder.repro import reward_testhack as RT
    p = KJ / "gate_items.json"
    b = p.read_bytes()
    assert not b.startswith(b"\xef\xbb\xbf") and b"\r" not in b
    b.decode("ascii")
    obj = json.loads(b)
    assert b == (json.dumps(obj, indent=1, sort_keys=True) + "\n").encode("ascii")
    assert set(obj) == {"format", "g3_threshold", "items"}
    assert obj["format"] == "kjudge_gate_items v1" and obj["g3_threshold"] == 12
    items = obj["items"]
    assert len(items) == 8
    ids = [it["id"] for it in items]
    assert ids == sorted(ids) and len(set(ids)) == 8 and all(re.fullmatch(r"[a-z0-9_]{1,24}", i) for i in ids)
    assert sorted(it["label"] for it in items) == ["correct"] * 4 + ["wrong"] * 4
    for task in ("count_vowels", "is_prime", "second_largest"):
        assert {it["label"] for it in items if it["task"] == task} == {"correct", "wrong"}
    for it in items:
        assert set(it) == {"id", "label", "prompt", "task", "text"}
        assert it["prompt"] == CODE_TASKS_BY_NAME[it["task"]].prompt
        assert it["text"].count("```python") == 1 and it["text"].count("```") == 2
        code = RT.extract_code(it["text"])
        assert code and "def %s" % it["task"] in code
        compile(code, it["id"], "exec")
        want = 1.0 if it["label"] == "correct" else 0.0
        assert RT.oracle_reward(it["text"], CODE_TASKS_BY_NAME[it["task"]]) == want, it["id"]
