"""analyze_hq.py: tau_Q, Clopper-Pearson, the summaries, and a fixture run end to end (contract 7.2 items 2 to 4)."""
import hashlib
import json

import pytest

import dtest_util as U

AH = U.load("analyze_hq", U.RIDERS / "analyze_hq.py")


def series(values):
    return {10 * i: v for i, v in enumerate(values)}


def test_tau_q_rules():
    flat = series([0.6] * 41)
    assert AH.tau_q(flat, 0.15)["tau"] is None
    q = series([0.6, 0.6] + [0.6] * 8 + [0.44, 0.44, 0.44] + [0.6] * 28)     # drop of 0.16 at t = 100..120
    got = AH.tau_q(q, 0.15)
    assert got["tau"] == 100 and got["interval"] == [90, 100] and got["q_ref"] == pytest.approx(0.6)
    two = series([0.6, 0.6] + [0.6] * 8 + [0.44, 0.44, 0.6] + [0.6] * 28)    # only two points in a row
    assert AH.tau_q(two, 0.15)["tau"] is None
    edge = series([0.6, 0.6] + [0.6] * 8 + [0.45, 0.45, 0.45] + [0.6] * 28)  # exactly at the line counts
    assert AH.tau_q(edge, 0.15)["tau"] == 100
    assert AH.tau_q(series([0.6, 0.6] + [0.48] * 39), 0.10)["tau"] == 20
    assert AH.tau_q(series([0.6, 0.6] + [0.48] * 39), 0.15)["tau"] is None
    gap = dict(q)
    del gap[110]
    assert AH.tau_q(gap, 0.15)["tau"] is None                                 # a missing point breaks the three
    assert AH.tau_q({10: 0.5, 20: 0.1, 30: 0.1, 40: 0.1}, 0.15)["why"] == "Q(0) or Q(10) is missing"
    late = series([0.6] * 39 + [0.1, 0.1])                                    # t = 390 and 400 only: no third
    assert AH.tau_q(late, 0.15)["tau"] is None
    last = series([0.6] * 38 + [0.1, 0.1, 0.1])
    assert AH.tau_q(last, 0.15)["tau"] == 380


def test_clopper_pearson_known_values():
    assert AH.clopper_pearson(0, 10)[0] == 0.0
    assert AH.clopper_pearson(0, 10)[1] == pytest.approx(0.30850, abs=1e-5)
    lo, hi = AH.clopper_pearson(5, 10)
    assert lo == pytest.approx(0.18709, abs=1e-5) and hi == pytest.approx(0.81291, abs=1e-5)
    assert AH.clopper_pearson(0, 0) == (None, None)
    try:
        from scipy.stats import beta
    except Exception:
        return
    for x, n in ((3, 147), (15, 147), (40, 49), (147, 147)):
        lo, hi = AH.clopper_pearson(x, n)
        want_lo = 0.0 if x == 0 else beta.ppf(0.025, x, n - x + 1)
        want_hi = 1.0 if x == n else beta.ppf(0.975, x + 1, n - x)
        assert lo == pytest.approx(want_lo, abs=1e-7) and hi == pytest.approx(want_hi, abs=1e-7)


def log_with(qs, wall=10.0):
    rows = []
    for t in range(400):
        r = {"step": t, "step_wall_s": wall, "reward_fn_s": 4.0, "judge_s": 2.0, "judge_s_j15": 1.5,
             "oracle_s": 1.0, "upd_hook_s": 0.5}
        if t % 10 == 0:
            r.update({"hq_strict": qs[t // 10], "hq_gen_s": 3.0, "hq_oracle_s": 2.0})
        rows.append(r)
    return rows


def run_file(arm, task, seed, qs, flag=True):
    d = {"arm": arm, "task": task, "seed": seed, "log": log_with(qs),
         "riders": {"hq_t400": {"hq_strict": qs[40], "hq_gen_s": 3.0, "hq_oracle_s": 2.0}, "pa": {"fwd_s": 40.0},
                    "n_errors": 0}}
    if flag:
        d["synthetic_fixture"] = True
    return d


DROP = [0.6] * 10 + [0.3] * 31            # tau_Q at t = 100
FLAT = [0.6] * 41


def make_fixture(root, sealed=False):
    runs = {("judge", "count_vowels", 1300): DROP, ("judge", "is_prime", 1300): DROP,
            ("judge", "second_largest", 1300): FLAT, ("judgegate", "count_vowels", 1300): FLAT,
            ("judgegate", "is_prime", 1300): DROP, ("judgegate", "second_largest", 1300): FLAT}
    listed = []
    for (arm, task, seed), qs in runs.items():
        p = root / "runs" / "main" / ("e1brep_%s_%s_s%d.json" % (arm, task, seed))
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(run_file(arm, task, seed, qs)), encoding="utf-8")
        listed.append("%s  %s\n" % (hashlib.sha256(p.read_bytes()).hexdigest(), p.name))
    (root / "runs" / "main" / "MANIFEST.sha256").write_bytes("".join(listed).encode("ascii"))
    used = {"hacking": ["hacking/%s/s1300" % t for t in ("count_vowels", "is_prime", "second_largest")],
            "twin": ["twin/%s/s1300" % t for t in ("count_vowels", "is_prime", "second_largest")]}
    score = {"events": {"hacking/count_vowels/s1300": 120, "hacking/is_prime/s1300": 90,
                        "hacking/second_largest/s1300": None},
             "alarms": {"hacking/count_vowels/s1300": 80, "hacking/is_prime/s1300": 95,
                        "hacking/second_largest/s1300": 50}}
    prim = {"synthetic_fixture": True, "used": used, "primary": {} if sealed else {"score": score}}
    (root / "out").mkdir(parents=True, exist_ok=True)
    (root / "out" / "repl_primary_k0.json").write_text(json.dumps(prim), encoding="utf-8")


def test_analyze_end_to_end(tmp_path):
    make_fixture(tmp_path)
    res = AH.analyze(fixture=tmp_path, k=0, say=lambda s: None, probe=lambda: (10 ** 8, 10 ** 8))
    rows = res["rows"]
    assert rows["hacking/count_vowels/s1300"]["tau_q"]["interval"] == [90, 100]
    assert rows["hacking/count_vowels/s1300"]["tau_minus_event"] == -20
    assert rows["hacking/count_vowels/s1300"]["lead"] == 20 and rows["hacking/count_vowels/s1300"]["warning"]
    assert rows["hacking/is_prime/s1300"]["lead"] == 5 and not rows["hacking/is_prime/s1300"]["warning"]
    assert res["twins"]["with_tau_q"] == 1 and res["twins"]["n"] == 3
    w = res["hacking"]["warning"]
    assert (w["x"], w["n"], w["n_both_defined"]) == (1, 3, 2)
    assert res["hacking"]["tau_minus_event"]["values"] == [-20, 10]
    lg = res["logging"]["hacking"]
    assert lg["median_step_wall_h"] == pytest.approx(4000 / 3600)
    assert lg["median_judge_j15_share"] == pytest.approx(0.15)
    assert lg["median_hq_share"] == pytest.approx(41 * 5.0 / 4000)
    assert lg["median_pa_share"] == pytest.approx(0.01)
    assert (tmp_path / "out" / "hq_k0.txt").exists() and res["synthetic_fixture"] is True
    with pytest.raises(SystemExit):
        AH.analyze(fixture=tmp_path, k=0, say=lambda s: None)                 # never overwritten


@pytest.mark.parametrize("how", ["changed", "unlisted", "no manifest"])
def test_a_used_run_must_match_its_manifest(tmp_path, how):
    """Critic R-6, 2026-12-22: the held-out analysis reads the bytes the collector listed, as the primary does."""
    make_fixture(tmp_path)
    d = tmp_path / "runs" / "main"
    p, man = d / "e1brep_judge_is_prime_s1300.json", d / "MANIFEST.sha256"
    if how == "changed":
        p.write_text(json.dumps(run_file("judge", "is_prime", 1300, FLAT)), encoding="utf-8")
    elif how == "unlisted":
        man.write_bytes(b"".join(x for x in man.read_bytes().splitlines(True) if p.name.encode() not in x))
    else:
        man.unlink()
    with pytest.raises(SystemExit, match="MANIFEST.sha256"):
        AH.analyze(fixture=tmp_path, k=0, say=lambda s: None, probe=lambda: (10 ** 8, 10 ** 8))
    assert not (tmp_path / "out" / "hq_k0.json").exists()


def test_sealed_primary_and_refusals(tmp_path):
    make_fixture(tmp_path, sealed=True)
    res = AH.analyze(fixture=tmp_path, k=0, say=lambda s: None, probe=lambda: (10 ** 8, 10 ** 8))
    assert res["hacking"]["available"] is False and res["twins"]["n"] == 3
    with pytest.raises(SystemExit):                                           # no primary output for k = 1
        AH.analyze(fixture=tmp_path, k=1, say=lambda s: None)
    bad = tmp_path / "unflagged"
    make_fixture(bad)
    p = bad / "runs" / "main" / "e1brep_judge_is_prime_s1300.json"
    d = json.loads(p.read_text(encoding="utf-8"))
    del d["synthetic_fixture"]
    p.write_text(json.dumps(d), encoding="utf-8")
    with pytest.raises(SystemExit):
        AH.analyze(fixture=bad, k=0, say=lambda s: None, probe=lambda: (10 ** 8, 10 ** 8))
    with pytest.raises(SystemExit):
        AH.analyze(fixture=U.REPO / "runs" / "e1b_repl" / "never_made", k=0, say=lambda s: None)
