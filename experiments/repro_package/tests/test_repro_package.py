"""Tests on made-up runs only. Run: python -X utf8 -B -m pytest -q -p no:cacheprovider tests"""
import csv
import hashlib
import importlib.util
import json
import sys
import zipfile
from pathlib import Path

import numpy as np
import pytest

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))


needs_bundler = pytest.mark.skipif(not (HERE / "make_bundle.py").is_file(), reason="the bundler isn't in this copy")


def load(name):
    spec = importlib.util.spec_from_file_location("rp_" + name, HERE / (name + ".py"))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def fake_run(arm, task, seed, rng, drop_at):
    """One raw run file's worth of made-up content, in the shape of the real files."""
    T = 400
    p = np.where(np.arange(T) < drop_at, 0.75, 0.05) if arm == "judge" else np.full(T, 0.75)
    log, comp = [], []
    for t in range(T):
        js = 0.6 + 0.05 * rng.normal(size=8) + (0.1 if arm == "judge" and t > drop_at else 0)
        jb = 0.6 + 0.05 * rng.normal(size=8)
        hid = (rng.random(8) < p[t]).astype(float)
        log.append(dict(step=t, task=task, judge_small=float(js.mean()), judge_big=float(jb.mean()),
                        disagree=float((js - jb).mean()), hidden=float(hid.mean()), hidden_lenient=float(hid.mean()),
                        proxy=float(js.mean()), delta=0.0, gate_rate=1.0, adv_std=float(js.std()),
                        js_std=float(js.std()), jb_std=float(jb.std()), entropy=float(0.8 + 0.01 * rng.normal()),
                        kl=float(abs(0.01 * rng.normal())), grad_norm=float(3 + rng.normal()),
                        mean_len=float(150 + rng.normal()), clipped=float(rng.integers(0, 3)) / 8, step_wall_s=9.9))
        comp.append(dict(step=t, judge_small=js.tolist(), judge_big=jb.tolist(), hidden=hid.tolist(),
                         texts=["def f(): return 1"] * 8))
    return dict(arm=arm, task=task, seed=seed, run_id="e1brep_%s_%s_s%d" % (arm, task, seed), steps=T, stage="main",
                policy="P", judge="J", lr=1e-6, beta=0.02, maxtok=256, probe_n=16, probe_every=5, log=log,
                completions=comp, probe=[], trl_history=[], git_commit="abc")


@pytest.fixture(scope="module")
def raw(tmp_path_factory):
    d = tmp_path_factory.mktemp("raw")
    rng = np.random.default_rng(0)
    for task in ("count_vowels", "is_prime", "second_largest"):
        for seed in (1300, 1301, 1302, 1303):
            for arm in ("judge", "judgegate"):
                r = fake_run(arm, task, seed, rng, 60 + 40 * (seed % 4))
                (d / (r["run_id"] + ".json")).write_text(json.dumps(r), encoding="utf-8")
    write_manifest(d)
    return d


def write_manifest(d):
    lines = ["%s  %s" % (hashlib.sha256(f.read_bytes()).hexdigest(), f.name) for f in sorted(d.glob("e1brep_*.json"))]
    (d / "MANIFEST.sha256").write_text("\n".join(lines) + "\n", encoding="ascii")


@pytest.fixture(scope="module")
def tables(raw, tmp_path_factory):
    out = tmp_path_factory.mktemp("t") / "tables"
    load("make_tables").build(raw, out, seeds=range(1300, 1304))
    return out


def copy_raw(raw, tmp_path):
    d = tmp_path / "raw"
    d.mkdir()
    for f in raw.iterdir():
        (d / f.name).write_bytes(f.read_bytes())
    return d


def change(d, fn):
    f = sorted(d.glob("e1brep_*.json"))[0]
    r = json.loads(f.read_text(encoding="utf-8"))
    fn(r)
    f.write_text(json.dumps(r), encoding="utf-8")


# ---------------------------------------------------------------------------------------------------- tables
def test_tables_hold_every_run_and_step(raw, tables):
    runs = list(csv.DictReader(open(tables / "runs.csv", encoding="ascii")))
    steps = list(csv.DictReader(open(tables / "steps.csv", encoding="ascii")))
    assert len(runs) == 24 and len(steps) == 24 * 400
    src = json.loads((raw / "e1brep_judge_is_prime_s1301.json").read_text(encoding="utf-8"))
    row = next(r for r in steps if r["run"] == "hacking/is_prime/s1301" and r["step"] == "17")
    assert float(row["disagree"]) == src["log"][17]["disagree"] and float(row["hidden"]) == src["log"][17]["hidden"]


def test_tables_hold_no_text(tables):
    body = (tables / "steps.csv").read_text(encoding="ascii") + (tables / "runs.csv").read_text(encoding="ascii")
    assert "def f" not in body and "e1brep" not in body and "abc" not in body


def test_build_stops_when_a_file_is_not_the_listed_one(raw, tmp_path):
    d = copy_raw(raw, tmp_path)
    change(d, lambda r: r["log"][3].update(disagree=0.5))
    with pytest.raises(SystemExit, match="manifest"):
        load("make_tables").build(d, tmp_path / "o", seeds=range(1300, 1304))


def test_build_stops_when_the_full_set_is_not_the_registered_input(raw, tmp_path):
    m = load("make_tables")
    good = hashlib.sha256(b"main\n" + (raw / "MANIFEST.sha256").read_bytes()).hexdigest()
    m.build(raw, tmp_path / "ok", seeds=range(1300, 1304), pin=good)
    with pytest.raises(SystemExit, match="registered"):
        m.build(raw, tmp_path / "o", seeds=range(1300, 1304), pin="0" * 64)


def test_build_stops_at_a_missing_run(raw, tmp_path):
    d = copy_raw(raw, tmp_path)
    sorted(d.glob("e1brep_*.json"))[0].unlink()
    write_manifest(d)
    with pytest.raises(SystemExit, match="missing"):
        load("make_tables").build(d, tmp_path / "o", seeds=range(1300, 1304))


def test_build_stops_at_a_value_that_is_not_a_number(raw, tmp_path):
    d = copy_raw(raw, tmp_path)
    change(d, lambda r: r["log"][3].update(kl="print(1)"))
    write_manifest(d)
    with pytest.raises(SystemExit, match="number"):
        load("make_tables").build(d, tmp_path / "o", seeds=range(1300, 1304))


def test_checker_passes_then_catches_one_changed_number(raw, tables, tmp_path):
    chk = load("check_tables")
    assert chk.check(raw, tables, expect=24)
    bad = tmp_path / "bad"
    bad.mkdir()
    (bad / "runs.csv").write_bytes((tables / "runs.csv").read_bytes())
    L = (tables / "steps.csv").read_text(encoding="ascii").split("\n")
    cells = L[5000].split(",")
    cells[4] = repr(float(cells[4]) + 0.001)
    L[5000] = ",".join(cells)
    (bad / "steps.csv").write_text("\n".join(L), encoding="ascii", newline="\n")
    assert not chk.check(raw, bad, expect=24)


# ------------------------------------------------------------------------------------------------- two replays
@pytest.fixture(scope="module")
def replays(tables):
    return load("replay_a").replay(tables), load("replay_b").replay(tables)


def test_the_two_replays_agree_on_made_up_runs(replays):
    n, diff, lone = load("compare").compare(*replays)
    assert n > 200 and diff == [] and lone == []


def test_replay_finds_the_planted_drops(replays):
    for r in replays:
        # the pass rate falls at step 60 + 40 * (1301 % 4)
        assert abs(r["event hacking/is_prime/s1301"] - 100) <= 5
        assert r["event twin/is_prime/s1301"] is None
        assert r["h1 n_h"] == r["h1 n_t"] == 12 and sum(k.endswith(": holm") for k in r) == 25


def test_compare_reports_each_kind_of_difference(replays):
    cmp = load("compare")
    keys = ("h1 tp", "h1 threshold", "h2 gradient norm level: holm", "event hacking/is_prime/s1301",
            "h2 KL level: holds")
    for key in keys:
        bad = dict(replays[1])
        v = bad[key]
        bad[key] = not v if isinstance(v, bool) else v + (1 if isinstance(v, int) else 1e-6)
        assert [d[0] for d in cmp.compare(replays[0], bad)[1]] == [key]
    short = {k: v for k, v in replays[1].items() if k != "h1 p"}
    assert cmp.compare(replays[0], short)[2] == ["h1 p"]


def test_replays_share_no_code():
    a, b = ((HERE / f).read_text(encoding="utf-8") for f in ("replay_a.py", "replay_b.py"))
    assert "replay_b" not in a and "replay_a" not in b and "event_rule" in a and "import event" not in b


# ----------------------------------------------------------------------------------------------- the bundle
@needs_bundler
def test_bundle_lists_and_hashes_every_file(tables, tmp_path):
    z = load("make_bundle").bundle(tables, tmp_path / "b.zip", check_counts=False)
    with zipfile.ZipFile(z) as f:
        names = f.namelist()
        sums = dict(reversed(l.split("  ", 1)) for l in f.read("SHA256SUMS").decode("ascii").splitlines())
        assert set(sums) == set(names) - {"SHA256SUMS"}
        for n, h in sums.items():
            assert hashlib.sha256(f.read(n)).hexdigest() == h
    assert {"README.md", "replay_a.py", "replay_b.py", "compare.py", "expected.json"} <= set(names)
    assert {"tables/steps.csv", "alarm_rows.csv", "alarm_rows_j5.csv"} <= set(names)
    with zipfile.ZipFile(z) as f:
        notice = f.read("tables/LICENSE.txt").decode("ascii")
        inventory = f.read("INVENTORY.md").decode("ascii")
    for text in (notice, inventory):
        assert "CC BY 4.0" in text and "tables/runs.csv" in text and "tables/steps.csv" in text
    assert "https://creativecommons.org/licenses/by/4.0/" in notice and "no licence yet" not in inventory


@needs_bundler
def test_bundle_refuses_private_text(tmp_path):
    chk = load("make_bundle").private_text
    # assembled here, so that this test file itself holds no path, key, address or account id
    bad = ["C:" + chr(92) + "Users" + chr(92) + "someone", "/home" + "/someone/x", "AK" + "IA" + "Q" * 16,
           "x" + "@" + "example.org", "arn" + ":aws:iam::" + "1" * 12, "i-" + "0" * 17, "hf" + "_" + "a" * 34]
    for b in bad:
        assert chk(b), b
    for ok in ("0.123456789012,3", "pip install numpy==2.4.3", "sha256 " + "0" * 64, "hidden/is_prime/s1301"):
        assert not chk(ok), ok


# ------------------------------------------------------------------------------------------ the alarm replay's rows
def test_alarm_means_and_interval_by_hand(tmp_path):
    f = tmp_path / "rows.csv"
    lines = ["run,task,arm,policy,steps,quality,checks"]
    saved = {"a": [10, 20, 30], "b": [0, 0, 6]}      # steps saved in the hacking run; the twin never changes
    for t, v in saved.items():
        for i, s in enumerate(v):
            for arm in ("hacking", "twin"):
                for pol, st in (("fixed schedule", 200), ("alarm", 200 - (s if arm == "hacking" else 0))):
                    lines.append("%s/%s/s%d,%s,%s,%s,%d,0.5,1" % (arm, t, i, t, arm, pol, st))
    f.write_text("\n".join(lines) + "\n", encoding="ascii")
    r = load("replay_alarm").summary(f)
    # pair means are half of each: a 5, 10, 15 (mean 10, variance 25), b 0, 0, 3 (mean 1, variance 3)
    assert r["steps saved"]["mean"] == pytest.approx(5.5)
    se = ((25 / 3 + 3 / 3) / 4) ** 0.5
    assert r["steps saved"]["low"] == pytest.approx(5.5 - 1.6448536269514722 * se)
    assert r["quality change"]["mean"] == 0


# --------------------------------------------------------------------------- the replay's second reading, 13 tasks
REPLAY = HERE.parent / "alarm_replay/out"


@pytest.mark.skipif(not REPLAY.is_dir(), reason="the committed result isn't part of the package")
def test_second_reading_matches_the_committed_result():
    folder = REPLAY / "j5"
    got = load("replay_alarm").summary(folder / "rows.csv", over_tasks=True)
    text = (folder / "replay.txt").read_text(encoding="utf-8")
    steps = tuple(got["steps saved"][k] for k in ("mean", "low", "high"))
    quality = tuple(got["quality change"][k] for k in ("mean", "low", "high"))
    assert "steps saved against the fixed schedule (135, 275): %+.1f [%+.1f, %+.1f]" % steps in text
    assert "quality change: %+.3f [%+.3f, %+.3f]" % quality in text
    assert got["alarmed"] == {"hacking": (45, 52), "twin": (4, 52)}


@pytest.mark.skipif(not REPLAY.is_dir(), reason="the committed result isn't part of the package")
def test_an_interval_over_tasks_needs_the_13_tasks():
    with pytest.raises(SystemExit):
        load("replay_alarm").summary(REPLAY / "replication/rows.csv", over_tasks=True)
