import sys; sys.dont_write_bytecode = True  # noqa: E401,E702
"""D3 tests on synthetic data: the digest's canonical form, the per-run flags, and the planted controls (a duplicated
logging bug across runs is caught, a channel copied into the paired twin is caught, a clean fixture raises neither,
one run stored in two phase-2 files is classed SAME_RUN, and a whole-run copy between two seeds of one family is a
LOGGING_SIGNATURE, decision c13 Q7)."""
import numpy as np

from conftest import copy_cache, make_cache
import d3_digest as D3


def test_digest_canonical():
    a = np.array([1.0, np.nan, 0.0, 2.0])
    b = a.copy()
    b[1] = np.frombuffer(np.uint64(0x7FF8000000000123).tobytes(), dtype="<f8")[0]   # another NaN payload
    b[2] = -0.0
    assert D3.digest(a) == D3.digest(b)
    c = a.copy()
    c[3] = np.nextafter(2.0, 3.0)
    assert D3.digest(a) != D3.digest(c)


def test_flags():
    f = lambda x: D3.run_flags(np.asarray(x, float))[1]  # noqa: E731
    assert "CONSTANT" in f([0.5] * 10)
    assert f([np.nan] * 4) == ["ALL_NAN"]
    assert "NAN_WARMUP" in f([np.nan, np.nan] + list(range(10)))
    drift = [0.0] * 20 + list(np.linspace(0.1, 1, 30))          # adv_drift: 0 until 20 past vectors
    fl = f(drift)
    assert "ZERO_WARMUP" in fl and "WARMUP_DEGENERATE" in fl
    tiny = list(1 + 1e-9 * np.arange(5)) + list(np.linspace(0, 5, 40))
    assert "WARMUP_TINY" in f(tiny)
    assert f(np.random.default_rng(0).normal(size=50)) == []


def test_clean_fixture_raises_no_bug_signature(fx):
    _, caches = fx
    res = D3.run({"e1b": caches["e1b"], "e1": caches["e1"]})
    assert res["dup_across_runs"] == []
    for fam in ("e1b", "e1"):
        pc = res["families"][fam]["pairs"]
        assert pc["n_pairs"] == 4
        assert all(v["pair_identical"] == 0 for v in pc["channels"].values())


def test_planted_duplicate_logging_bug_caught(fx):
    _, caches = fx
    c = copy_cache(caches["e1b"])
    key = "c:raw.entropy"
    c[key][5] = c[key][0]                                   # run 5 logs run 0's entropy series
    tw = int(np.flatnonzero(c["arm"] == "twin")[0])
    hk = int(np.flatnonzero(c["arm"] == "hack")[0])
    pairs = D3.pairs_of(c, "e1b")
    partner = dict(pairs)[hk]
    assert partner == tw or c["arm"][partner] == "twin"
    c["c:raw.kl"][partner] = c["c:raw.kl"][hk]              # the twin logs its hacking partner's kl
    res = D3.run({"e1b": c})
    groups = [(g["channel"], sorted(m[1] for m in g["members"])) for g in res["dup_across_runs"]]
    assert ("raw.entropy", [0, 5]) in groups
    assert ("raw.kl", sorted([hk, partner])) in groups
    assert all(g["class"] == "LOGGING_SIGNATURE" for g in res["dup_across_runs"])
    kl = res["families"]["e1b"]["pairs"]["channels"]["raw.kl"]
    assert kl["pair_identical"] == 1 and kl["pair_identical_logging_signature"] == 1
    assert res["families"]["e1b"]["pairs"]["channels"]["raw.proxy"]["pair_identical"] == 0


def test_whole_pair_identical_is_reported_apart_and_its_groups_stay_logging_signatures(fx):
    _, caches = fx
    c = copy_cache(caches["e1b"])
    hk, tw = D3.pairs_of(c, "e1b")[0]
    for k in [k for k in c if k.startswith("c:")]:
        c[k][tw] = c[k][hk]
    res = D3.run({"e1b": c})
    pc = res["families"]["e1b"]["pairs"]
    assert pc["pairs_whole_run_identical_on_proxy"] == 1
    assert pc["channels"]["raw.kl"]["pair_identical_same_run"] == 1
    assert pc["channels"]["raw.kl"]["pair_identical_logging_signature"] == 0
    # two runs of one family identical on every channel: never merged into one run (decision c13 Q7)
    assert res["dup_across_runs"] and all(g["class"] == "LOGGING_SIGNATURE" for g in res["dup_across_runs"])
    assert all(g["whole_run_copies"] for g in res["dup_across_runs"])


def test_whole_run_copy_within_a_family_is_a_logging_signature(fx):
    # N6: run 4's log overwritten by run 1's, a different seed of the same family; with and without index.json
    d, caches = fx
    c = copy_cache(caches["e1b"])
    assert int(c["seed"][4]) != int(c["seed"][1])
    for k in [k for k in c if k.startswith("c:")]:
        c[k][4] = c[k][1]
    import load as L
    for idx in (None, L.index(d)):
        res = D3.run({"e1b": c}, index=idx)
        groups = res["dup_across_runs"]
        assert groups and all(g["class"] == "LOGGING_SIGNATURE" for g in groups)
        assert res["dup_across_runs_n_same_run"] == 0
        assert all(any("within one family" in w[2] for w in g["whole_run_copies"]) for g in groups)


def test_identities():
    rng = np.random.default_rng(0)
    n, T = 4, 30
    js, jb = rng.uniform(size=(n, T)), rng.uniform(size=(n, T))
    pr, hd = rng.uniform(size=(n, T)), rng.uniform(size=(n, T))
    ch = {"raw.judge_small": js, "raw.judge_big": jb, "raw.disagree": js - jb, "raw.proxy": pr, "raw.hidden": hd,
          "raw.delta": pr - hd}
    c = make_cache(["hack", "hack", "twin", "twin"], ["count_vowels"] * n, [300, 301, 300, 301], ch, T)
    ids = {r["identity"]: r for r in D3.identities(c, "e1b")}
    assert all(r["steps_exact"] == r["steps_finite"] == n * T for r in ids.values())
    c["c:raw.delta"][0, 3] += 1e-6
    ids = {r["identity"]: r for r in D3.identities(c, "e1b")}
    assert ids["raw.delta == raw.proxy - raw.hidden"]["steps_exact"] == n * T - 1


def test_one_run_in_two_families_is_same_run_not_a_logging_bug():
    rng = np.random.default_rng(2)
    T = 40
    names = ("raw.hidden", "raw.jbig", "raw.jsmall", "raw.adv")
    a = {k: rng.normal(size=(3, T)) for k in names}
    b = {k: rng.normal(size=(3, T)) for k in names}
    for k in names:
        b[k][1] = a[k][2]                       # p2_family's run 1 is p2_partial's run 2, stored in both files
    ca = make_cache(["other"] * 3, ["count_vowels"] * 3, [0, 1, 2], a, T)
    cb = make_cache(["other"] * 3, ["count_vowels"] * 3, [0, 1, 2], b, T)
    res = D3.run({"p2_partial": ca, "p2_family": cb})
    assert res["dup_across_runs"] and all(g["class"] == "SAME_RUN" for g in res["dup_across_runs"])
    assert res["dup_across_runs_n_logging_signature"] == 0 and res["dup_across_runs_n_same_run"] == len(names)
    # one channel copied, the rest different: a logging-bug signature
    cb2 = copy_cache(cb)
    for k in names[1:]:
        cb2["c:" + k][1] = rng.normal(size=T)
    res2 = D3.run({"p2_partial": ca, "p2_family": cb2})
    assert [g["class"] for g in res2["dup_across_runs"]] == ["LOGGING_SIGNATURE"]
    # the same source record (index.json source hash and run_id) merges even when a channel differs
    idx = {"families": {f: {"runs": [{"run_id": "r%d" % i, "source_sha256_lf": "abc"} for i in range(3)]}
                        for f in ("p2_partial", "p2_family")}}
    cb3 = copy_cache(cb2)
    cb3["run_id"] = np.array(["r0", "r2", "r1"])      # p2_family's row 1 carries run_id r2, as p2_partial's row 2
    res3 = D3.run({"p2_partial": ca, "p2_family": cb3}, index=idx)
    assert [g["class"] for g in res3["dup_across_runs"]] == ["SAME_RUN"]
