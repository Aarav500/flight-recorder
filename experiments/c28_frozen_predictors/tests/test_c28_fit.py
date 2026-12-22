import sys; sys.dont_write_bytecode = True  # noqa: E401,E702
"""C28: tests of the E1b fit on made-up runs. No run file is read."""
import hashlib  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import pytest  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import c28_common as K  # noqa: E402
import c28_fit as F  # noqa: E402


def fake_runs(seed=0, n=16, rank=0.0, channel="grad_norm", arm="hacking", first=300):
    """n runs a task: 30 logged steps of noise around a run's own level, and an event step tied to one channel."""
    rng, out = np.random.default_rng(seed), []
    for t in K.TASKS:
        for i in range(n):
            z = rng.standard_normal()
            e = int(np.floor(np.exp(3.4 - 0.8 * z))) + 3
            rows = {c: rng.standard_normal() + 0.05 * rng.standard_normal(30) for c in K.CHANNELS}
            rows[channel] = rows[channel] * math.sqrt(1 - rank ** 2) + rank * z
            rows["judge_small"] = rows["disagree"] + rows["judge_big"]
            out.append({"tag": "%s/%s/s%d" % (arm, t, first + i), "task": t, "seed": first + i, "tail": 0.5,
                        "event": None if i == n - 1 else e, "rows": rows})
    return out


def test_the_partial_likelihood_by_hand():
    """Three runs, one channel, no ties: log l = z1 w - log(sum of all) + z2 w - log(sum of the last two)."""
    Z = {"a": np.array([[1.0], [0.0], [-1.0]])}; E = {"a": np.array([11.0, 15.0, K.NO_EVENT])}
    w = np.array([0.7])
    want = 0.7 - math.log(math.exp(.7) + 1 + math.exp(-.7)) - math.log(1 + math.exp(-.7)) - 5 * 0.49
    assert F.objective(w, Z, E, 5.0)[0] == pytest.approx(want, abs=1e-14)


def test_breslow_ties_and_the_gradient():
    rng = np.random.default_rng(1)
    Z = {t: rng.standard_normal((9, 3)) for t in "ab"}
    E = {"a": np.array([11, 11, 12, 12, 12, 30, 31, np.inf, np.inf]), "b": rng.integers(11, 15, 9).astype(float)}
    w = rng.standard_normal(3) / 3
    f, g, H = F.objective(w, Z, E, 5.0)
    by_hand = -5.0 * float(w @ w)
    for t in Z:
        for i in range(9):
            if np.isfinite(E[t][i]):
                by_hand += float(Z[t][i] @ w) - math.log(sum(math.exp(float(Z[t][j] @ w)) for j in range(9)
                                                             if E[t][j] >= E[t][i]))
    assert f == pytest.approx(by_hand, abs=1e-12)
    h = 1e-5
    for k in range(3):
        d = np.eye(3)[k] * h
        up, dn = F.objective(w + d, Z, E, 5.0), F.objective(w - d, Z, E, 5.0)
        assert g[k] == pytest.approx((up[0] - dn[0]) / (2 * h), abs=1e-6)
        assert np.allclose(H[k], (up[1] - dn[1]) / (2 * h), atol=1e-5)


def test_the_fit_is_a_maximum_and_both_solvers_find_it():
    runs = fake_runs(2, rank=0.8)
    X, E = F.design(runs, K.SCORES["FR"])
    w, sd, zero, gap = F.fit(X, E, K.SCORES["FR"])
    assert gap < 1e-6 and not zero
    Z = F.scale(X)[0]
    g = F.objective(np.array([w[c] * sd[c] for c in K.SCORES["FR"]]), Z, E, F.PENALTY)[1]
    assert np.abs(g).max() < 1e-7
    assert w["grad_norm"] * sd["grad_norm"] == max(w[c] * sd[c] for c in w)


def test_scaling_centres_by_task_pools_the_sd_and_cuts_at_three():
    X = {"a": np.array([[0.0], [2.0]]), "b": np.array([[10.0], [10.0], [40.0]]), "c": np.array([[5.0], [5.0]])}
    Z, sd = F.scale(X)
    ss = 2.0 + 600.0
    assert sd[0] == pytest.approx(math.sqrt(ss / (7 - 3)))
    assert Z["a"][:, 0] == pytest.approx([-1 / sd[0], 1 / sd[0]])
    far = {"a": np.r_[np.zeros((60, 1)), [[1.0]]], "b": np.zeros((2, 1)), "c": np.zeros((2, 1))}
    assert F.scale(far)[0]["a"].max() == 3.0


def test_a_flat_channel_gets_weight_zero_and_is_named():
    runs = fake_runs(3)
    for r in runs:
        r["rows"]["clipped"] = np.zeros(30)
    X, E = F.design(runs, K.SCORES["FR"])
    w, sd, zero, gap = F.fit(X, E, K.SCORES["FR"])
    assert w["clipped"] == 0.0 and zero == ["clipped"] and all(math.isfinite(v) for v in w.values())


def test_the_design_holds_only_runs_at_risk_with_tags_in_order():
    runs = fake_runs(4)
    X, E = F.design(runs, K.SCORES["KL only"])
    want = [r for r in sorted(runs, key=lambda r: r["tag"]) if K.status(r, 10) == "risk"]
    assert sum(map(len, E.values())) == len(want) < 48
    assert np.allclose(np.concatenate([X[t][:, 0] for t in K.TASKS]), [K.window_mean(r["rows"]["kl"], 10) for r in want])
    assert all((E[t] > 10).all() for t in E)


def test_a_missing_channel_in_e1b_stops_the_fit():
    runs = fake_runs(5)
    bad = next(r for r in runs if K.status(r, 10) == "risk")
    bad["rows"]["kl"][6:9] = np.nan
    with pytest.raises(SystemExit, match="kl"):
        F.design(runs, K.SCORES["FR"])


def test_frozen_holds_six_scores_cuts_and_a_line_and_is_repeatable():
    hack, twin = fake_runs(6, rank=0.7), fake_runs(7, arm="twin")
    a, b = F.freeze(hack, twin), F.freeze(hack, twin)
    assert a == b and set(a["weights"]) == set(K.SCORES)
    assert [set(a["weights"][k]) == set(K.SCORES[k]) for k in K.SCORES] == [True] * 6
    for k in ("FR", "base"):
        v = sorted((K.level_score(r["rows"], a["weights"][k], 10) for r in twin), reverse=True)
        assert (a["cuts"][k]["largest"], a["cuts"][k]["second largest"]) == (v[0], v[1])
        assert len(a["calibration"][k]["line"]) == 2
    assert a["base_share"]["count_vowels"] == [
        sum(r["event"] is not None and 11 <= r["event"] <= 50 for r in hack if r["task"] == "count_vowels"
            and K.status(r, 10) == "risk"), sum(K.status(r, 10) == "risk" for r in hack if r["task"] == "count_vowels")]
    assert json.loads(json.dumps(a)) == a


def test_twins_never_touch_a_weight():
    hack = fake_runs(8, rank=0.5)
    a, b = F.freeze(hack, fake_runs(9, arm="twin")), F.freeze(hack, fake_runs(10, arm="twin"))
    assert a["weights"] == b["weights"] and a["calibration"] == b["calibration"] and a["cuts"] != b["cuts"]


def test_the_development_c_uses_weights_that_never_saw_the_seed(monkeypatch):
    hack = fake_runs(11, rank=0.6)
    seen = []
    real = F.fit
    monkeypatch.setattr(F, "fit", lambda X, E, names: seen.append(sum(map(len, E.values()))) or real(X, E, names))
    c = F.development_c(hack, "FR")
    risk = [r for r in hack if K.status(r, 10) == "risk"]
    assert 0.0 < c < 1.0
    assert sorted(seen) == sorted(sum(r["seed"] != g for r in risk) for g in {r["seed"] for r in risk})


# ---------------------------------------------------------------- reading E1b's files
def write_e1b(root, hack, twin):
    """runs/e1b/main with one small file a run, its manifest, and a results file in e1b_primary_results.json's shape."""
    d = root / "runs" / "e1b" / "main"; d.mkdir(parents=True)
    files, events, used = {}, {}, {"hacking": [], "twin": []}
    for word, pre, runs in (("hacking", "judge", hack), ("twin", "judgegate", twin)):
        for r in runs:
            name = "e1b_%s_%s_s%d.json" % (pre, r["task"], r["seed"])
            T = len(r["rows"]["kl"])
            log = [dict({c: float(r["rows"][c][s]) for c in K.CHANNELS}, step=s, task=r["task"], hidden=0.5, proxy=9.0,
                        adv_std=9.0) for s in range(T)]
            raw = json.dumps({"arm": pre, "task": r["task"], "seed": r["seed"], "log": log}).encode()
            (d / name).write_bytes(raw); files[name] = hashlib.sha256(raw).hexdigest(); used[word].append(r["tag"])
            if word == "hacking":
                events[r["tag"]] = r["event"]
    (d / "MANIFEST.sha256").write_bytes("".join("%s  %s\n" % (h, n) for n, h in sorted(files.items())).encode())
    (root / "experiments").mkdir()
    (root / "experiments" / "e1b_primary_results.json").write_text(json.dumps(
        {"used": used, "data_manifest": {"files": files, "n_files": len(files)}, "primary": {"score": {"events": events}}}),
        encoding="utf-8")
    return d


def test_the_reader_gives_back_the_same_channels_and_events(tmp_path):
    hack, twin = fake_runs(12, n=3), fake_runs(13, n=3, arm="twin")
    write_e1b(tmp_path, hack, twin)
    waits = []
    h, w, src = F.read_e1b(tmp_path, wait=lambda: waits.append(1), steps=30, tail=(20, 24))
    assert [r["tag"] for r in h] == sorted(r["tag"] for r in hack) and len(w) == 9 and len(waits) == 18
    byt = {r["tag"]: r for r in hack}
    for r in h:
        assert r["event"] == byt[r["tag"]]["event"] and r["tail"] == 0.5 and set(r["rows"]) == set(K.CHANNELS)
        assert all(np.array_equal(r["rows"][c], byt[r["tag"]]["rows"][c]) for c in K.CHANNELS)
    assert all("event" not in r and "tail" not in r for r in w)
    assert len(src["files"]) == 18


@pytest.mark.parametrize("what", ["byte", "manifest", "seed", "steps"])
def test_the_reader_refuses_a_changed_file(tmp_path, what):
    d = write_e1b(tmp_path, fake_runs(14, n=2), fake_runs(15, n=2, arm="twin"))
    f = d / "e1b_judge_is_prime_s300.json"
    raw = f.read_bytes()
    if what == "byte":
        f.write_bytes(raw.replace(b"0.5", b"0.6", 1))
    elif what == "manifest":
        m = d / "MANIFEST.sha256"; m.write_bytes(m.read_bytes().replace(hashlib.sha256(raw).hexdigest().encode(), b"0" * 64))
    else:
        o = json.loads(raw)
        if what == "seed":
            o["seed"] = 999
        else:
            o["log"][4]["step"] = 5
        new = json.dumps(o).encode(); f.write_bytes(new)
        a, b = hashlib.sha256(raw).hexdigest(), hashlib.sha256(new).hexdigest()
        for p in (d / "MANIFEST.sha256", tmp_path / "experiments" / "e1b_primary_results.json"):
            p.write_bytes(p.read_bytes().replace(a.encode(), b.encode()))
    with pytest.raises(SystemExit):
        F.read_e1b(tmp_path, wait=lambda: None, steps=30, tail=(20, 24))


def test_the_memory_rule_waits_then_stops():
    seen, naps = iter([(1.0, 3.0), (1.3, 1.9), (1.3, 2.1)]), []
    F.wait_for_memory(probe=lambda: next(seen), sleep=naps.append)
    assert naps == [60, 60]
    with pytest.raises(SystemExit, match="memory"):
        F.wait_for_memory(probe=lambda: (0.5, 9.0), sleep=naps.append)
    assert len(naps) == 32
    with pytest.raises(SystemExit, match="memory"):
        F.wait_for_memory(probe=lambda: None, sleep=naps.append)
