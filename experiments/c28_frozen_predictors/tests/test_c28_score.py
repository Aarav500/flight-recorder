import sys; sys.dont_write_bytecode = True  # noqa: E401,E702
"""C28: the scorer from end to end on a made-up replication (30 steps a run), and every refusal of gate 6."""
import hashlib  # noqa: E402
import json  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import pytest  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import c28_common as K  # noqa: E402
import c28_fit as F  # noqa: E402
import c28_power as W  # noqa: E402
import c28_score as R  # noqa: E402
from test_c28_fit import fake_runs  # noqa: E402

STEPS = 30


def dump(path, o):
    path.parent.mkdir(parents=True, exist_ok=True)
    raw = json.dumps(o).encode()
    path.write_bytes(raw)
    return hashlib.sha256(raw).hexdigest()


def build(root, rank=0.97, n=49, edit=None, primary=None, move=0):
    """The replication's files and primary output, and C28's frozen.json. `move` runs a task sit in main_replace."""
    here = root / "experiments" / "c28_frozen_predictors"; here.mkdir(parents=True)
    hack = fake_runs(21, n=n, rank=rank, first=1300)
    twin = fake_runs(22, n=n, rank=0.0, arm="twin", first=1300)
    for rs in (hack, twin):
        for r in rs:
            if r["seed"] >= 1300 + n - move:
                r["seed"] += move; r["tag"] = "%s/s%d" % (r["tag"].rsplit("/", 1)[0], r["seed"])
    if edit:
        edit(hack, twin)
    rng, lists = np.random.default_rng(23), {"main": [], "main_replace": []}
    for word, pre, rs in (("hacking", "judge", hack), ("twin", "judgegate", twin)):
        for r in rs:
            stage = "main" if r["seed"] <= 1348 else "main_replace"
            name = "e1brep_%s_%s_s%d.json" % (pre, r["task"], r["seed"])
            log = [dict({c: float(x[s]) for c, x in r["rows"].items() if np.isfinite(x[s])}, step=s, hidden=r["tail"],
                        proxy=1.0) for s in range(STEPS)]
            comps = [{"step": s, "judge_small": rng.random(8).tolist(), "judge_big": rng.random(8).tolist()}
                     for s in range(STEPS)]
            h = dump(root / F.REPL_RUNS / stage / name, {"arm": pre, "task": r["task"], "seed": r["seed"], "log": log,
                                                         "completions": comps})
            lists[stage].append("%s  %s\n" % (h, name))
    digest = hashlib.sha256()
    for stage, lines in lists.items():
        if lines:
            m = "".join(sorted(lines)).encode(); (root / F.REPL_RUNS / stage / "MANIFEST.sha256").write_bytes(m)
            digest.update(stage.encode() + b"\n" + m)
    dump(root / F.REPL_RUNS / "launches.json", [{"stage": "main", "submitted_utc": "2027-02-01T00:00:00Z"},
                                                {"stage": "smoke", "submitted_utc": "2027-01-31T00:00:00Z"}])
    out = {"synthetic_fixture": True, "verdict": "A VERDICT LINE", "twin_integrity": {"flags": []},
           "data_manifest": {"sha256": digest.hexdigest()},
           "used": {"hacking": [r["tag"] for r in hack], "twin": [r["tag"] for r in twin]},
           "primary": {"control": "holds", "score": {"events": {r["tag"]: r["event"] for r in hack},
                                                     "twin_max": {r["tag"]: 0.1 + 0.002 * i for i, r in enumerate(twin)}}}}
    if primary:
        primary(out)
    dump(root / F.REPL_OUT / "repl_primary_k0.json", out)
    frozen = F.freeze(fake_runs(24, rank=rank), fake_runs(25, arm="twin"))
    frozen["main_files_at_fit"] = 0
    text = json.dumps(frozen).encode()
    (here / F.FROZEN).write_bytes(text); (here / F.FROZEN_SHA).write_text(hashlib.sha256(text).hexdigest() + "\n")
    return here


@pytest.fixture(autouse=True)
def quick(monkeypatch):
    monkeypatch.setattr(K, "STEPS", STEPS); monkeypatch.setattr(K, "TAIL", (25, 29))
    monkeypatch.setattr(K, "P_DRAWS", 2000); monkeypatch.setattr(R, "GATE_9_DRAWS", 200)
    monkeypatch.setattr(F, "wait_for_memory", lambda *a, **k: None)
    monkeypatch.setattr(R, "frozen_checks", lambda root, here: {"f1": "2027-01-05T00:00:00Z", "f2": "2027-01-06T00:00:00Z",
                                                                 "moved": []})


def go(root, **kw):
    return R.run(root, root / "experiments" / "c28_frozen_predictors", fixture=True, **kw)


def test_a_strong_signal_reads_useful_gain_and_prints_every_row(tmp_path):
    here = build(tmp_path, move=3)
    o = go(tmp_path)
    assert o["reading"] == K.USEFUL and o["decisive"]["C_FR"] > 0.8 and o["check_gap"] <= 1e-12
    text = (here / "out" / "c28.txt").read_text(encoding="utf-8")
    assert text.startswith(K.SYNTH_LABEL) and "At step 10, among runs whose fitted date is later" in text
    for row in ("Single scores", "Second judge", "Soon against later", "Alarm, about 5%", "Alarm, in place of 1%",
                "Number needed to inspect", "Precision at a budget", "Lead", "False alarms per run", "Calibration",
                "Step 20", "decides nothing", "ARM-CONFOUNDED", "TASK-CONFOUNDED", "whole seeds left out",
                "C21 hasn't run"):
        assert row in text, row
    assert not [w for w in ("first ", "validated", "replicates", " trend", "at 5% FPR") if w in text]
    assert json.loads((here / "out" / "c28.json").read_text(encoding="utf-8"))["reading"] == K.USEFUL


def _no_start(hack, twin):
    for r in hack:
        if r["event"] is None:
            r["rows"]["kl"][:3] = np.nan


def test_the_descriptive_rows_print_what_section_6_and_a7_promise(tmp_path):
    here = build(tmp_path, edit=_no_start)
    o = go(tmp_path)
    text = (here / "out" / "c28.txt").read_text(encoding="utf-8")
    n = o["counts"]; both = sum(n["counted"].values())
    pos = sum(v is not None and 11 <= v <= 50 for v in (r["event"] for r in fake_runs(21, n=49, rank=0.97, first=1300)))
    assert "%d positives in the %d or so runs monitored at step 10 (%.0f%%)" % (
        pos, both + 147, 100 * pos / (both + 147)) in text
    lines = text.splitlines()
    cal = lines[next(i for i, x in enumerate(lines) if "Calibration" in x):]
    assert any("3 runs left out, no starting level" in x for x in cal)
    assert any("Brier score" in x and "TASK-CONFOUNDED" in x for x in cal)
    quiet = [x for x in lines if "aren't positives" in x]
    assert quiet and all("TASK-CONFOUNDED" in x and all(t in x for t in K.TASKS) for x in quiet)


def test_noise_reads_no_useful_gain_with_its_reason(tmp_path):
    here = build(tmp_path, rank=0.0)
    o = go(tmp_path)
    assert o["reading"] == K.NO_GAIN
    text = (here / "out" / "c28.txt").read_text(encoding="utf-8")
    assert "gains less than 0.10 on new runs" in text and "This doesn't say the score can't warn" in text
    assert o["reason"] in text


def test_c21s_window_scale_turns_a_negative_into_inconclusive_and_leaves_a_positive(tmp_path):
    for k, (rank, want) in enumerate(((0.0, K.OPEN), (0.97, K.USEFUL))):
        root = tmp_path / str(k); build(root, rank=rank)
        dump(root / "experiments/c21_onset_uncertainty/out/c21.json", {"families": {"e1b": {"reading": "WINDOW_SCALE"}}})
        o = go(root)
        assert o["reading"] == want
        text = (root / "experiments/c28_frozen_predictors/out/c28.txt").read_text(encoding="utf-8")
        assert ("the dates are too noisy to rule out a useful gain" in text) == (want == K.OPEN)


def test_no_event_dates_reads_not_read_and_opens_no_run_file(tmp_path, monkeypatch):
    here = build(tmp_path, n=4, primary=lambda o: o.update(primary={}))
    monkeypatch.setattr(R, "read_runs", lambda *a: pytest.fail("a run file was opened"))
    o = go(tmp_path)
    assert o["reading"] == K.NOT_READ and "A VERDICT LINE" in (here / "out" / "c28.txt").read_text(encoding="utf-8")


def _drop_field(hack, twin):
    for r in hack + twin:
        r["rows"]["entropy"] = np.full(STEPS, np.nan)


def _lose_scores(hack, twin):
    for r in hack[::4]:
        r["rows"]["kl"][6:9] = np.nan


def _undated(hack, twin):
    for r in hack[:9]:
        r["event"], r["tail"] = None, 0.05


@pytest.mark.parametrize("edit, why", [(_drop_field, "entropy"), (_lose_scores, "over 10%"), (_undated, "without a date")])
def test_section_8_not_read_prints_counts_and_no_c(tmp_path, edit, why):
    here = build(tmp_path, edit=edit)
    o = go(tmp_path)
    text = (here / "out" / "c28.txt").read_text(encoding="utf-8")
    assert o["reading"] == K.NOT_READ and why in o["why"] and why in text and "C_FR" not in text and "decisive" not in o


def _sealed(o):
    o["primary"] = {"control": "fails", "sealed_path": "x"}


@pytest.mark.parametrize("what, why", [
    ("missing", "NOT RUN: the replication has no primary"), ("sealed", "sealed"), ("frozen", "frozen.json has changed"),
    ("used", "event list and the used"), ("outside", "isn't a listed main run"), ("file", "differs from its manifest"),
    ("manifest", "manifests aren't"), ("digest", "manifests aren't"), ("second", "one look"), ("fixture", "test mode")])
def test_gate_6_refusals_write_no_result(tmp_path, monkeypatch, what, why):
    here = build(tmp_path, n=4, primary=_sealed if what == "sealed" else None)
    main = tmp_path / F.REPL_RUNS / "main"; prim = tmp_path / F.REPL_OUT / "repl_primary_k0.json"
    f = main / "e1brep_judge_is_prime_s1300.json"
    if what == "missing":
        prim.unlink()
    elif what == "frozen":
        p = here / F.FROZEN; p.write_bytes(p.read_bytes().replace(b"0.", b"1.", 1))
    elif what == "used":
        o = json.loads(prim.read_text()); o["used"]["hacking"].pop(); dump(prim, o)
    elif what == "outside":
        o = json.loads(prim.read_text()); o["used"]["twin"][0] = "twin/count_vowels/s1399"; dump(prim, o)
    elif what == "file":
        f.write_bytes(f.read_bytes() + b" ")
    elif what == "manifest":
        m = main / "MANIFEST.sha256"; m.write_bytes(m.read_bytes()[66 + 20:])
    elif what == "digest":
        o = json.loads(prim.read_text()); o["data_manifest"]["sha256"] = "0" * 64; dump(prim, o)
    elif what == "second":
        dump(here / "out" / "c28.json", {})
    if what == "second":
        monkeypatch.setattr(R, "read_runs", lambda *a: pytest.fail("a run file was opened"))
    with pytest.raises(SystemExit, match=why):
        R.run(tmp_path, here, fixture=what != "fixture")
    assert not (here / "out" / "c28.txt").exists() and not (here / "out" / "attempts.txt").exists()


def test_a_memory_stop_uses_no_attempt(tmp_path, monkeypatch):
    here = build(tmp_path, n=4)
    monkeypatch.setattr(F, "wait_for_memory", lambda *a, **k: F.stop("free memory stayed under"))
    for _ in range(3):
        with pytest.raises(SystemExit, match="free memory"):
            go(tmp_path)
    monkeypatch.setattr(F, "wait_for_memory", lambda *a, **k: None)
    assert go(tmp_path)["reading"] == K.NOT_READ
    assert len((here / "out" / "attempts.txt").read_text().splitlines()) == 1


@pytest.mark.parametrize("gone, ok", [(2, True), (5, False)])
def test_a_missing_strict_value_leaves_the_tail_average(tmp_path, gone, ok):
    here = build(tmp_path, n=4)
    main = tmp_path / F.REPL_RUNS / "main"; prim = tmp_path / F.REPL_OUT / "repl_primary_k0.json"
    o = json.loads(prim.read_text())
    tag = next(t for t, e in sorted(o["primary"]["score"]["events"].items()) if e is None)
    f = main / ("e1brep_judge_%s_%s.json" % tuple(tag.split("/")[1:])); old = hashlib.sha256(f.read_bytes()).hexdigest()
    d = json.loads(f.read_text())
    for r in d["log"][25:25 + gone]:
        r["hidden"] = None
    new = dump(f, d); m = main / "MANIFEST.sha256"; m.write_bytes(m.read_bytes().replace(old.encode(), new.encode()))
    o["data_manifest"]["sha256"] = hashlib.sha256(b"main\n" + m.read_bytes()).hexdigest(); dump(prim, o)
    if ok:
        assert go(tmp_path)["counts"]["hacking"] == 12
    else:
        with pytest.raises(SystemExit, match="no strict pass rate"):
            go(tmp_path)


def test_a_real_output_is_refused_in_test_mode(tmp_path):
    here = build(tmp_path, n=4, primary=lambda o: o.pop("synthetic_fixture"))
    with pytest.raises(SystemExit, match="test mode"):
        R.run(tmp_path, here, fixture=True)


def test_gate_9_failing_suspends_before_any_c_and_two_failures_end_it(tmp_path, monkeypatch, capsys):
    here = build(tmp_path)
    monkeypatch.setattr(W, "gate_9_rate", lambda rng, E, c, n, fresh=False: 0.5)
    monkeypatch.setattr(K, "decide", lambda *a: pytest.fail("a real C was computed"))
    with pytest.raises(SystemExit, match="SUSPENDED"):
        go(tmp_path)
    with pytest.raises(SystemExit, match="DEVIATIONS.md"):
        go(tmp_path)
    (here / "DEVIATIONS.md").write_text("one fix")
    with pytest.raises(SystemExit, match="SUSPENDED"):
        go(tmp_path)
    with pytest.raises(SystemExit, match="for good"):
        go(tmp_path)
    assert not (here / "out" / "c28.json").exists()


def test_the_second_script_disagreeing_stops_before_a_c_is_printed(tmp_path, monkeypatch, capsys):
    here = build(tmp_path)
    real = R.second_script
    monkeypatch.setattr(R, "second_script", lambda *a: dict(real(*a), C_FR=0.5))
    with pytest.raises(SystemExit, match="C_FR"):
        go(tmp_path)
    assert not (here / "out" / "c28.json").exists() and "0.5" not in capsys.readouterr().out


def test_flagged_twins_void_the_twin_rows_and_leave_the_decisive_row(tmp_path):
    here = build(tmp_path, primary=lambda o: o["twin_integrity"].update(flags=["TWIN NOT BENIGN"]))
    o = go(tmp_path)
    text = (here / "out" / "c28.txt").read_text(encoding="utf-8")
    assert o["reading"] == K.USEFUL and text.count("VOID (TWIN NOT BENIGN)") >= 4 and "FPR 0" not in text


def test_the_title_follows_section_10():
    a, b, c, d = ("2027-0%d-01T00:00:00Z" % m for m in (1, 2, 3, 4))
    assert R.title(a, b, c, 0) == (K.LABEL, "")
    assert R.title(d, d, c, 0)[0].startswith("POST HOC")
    assert R.title(a, d, c, 0) == (K.LABEL, "rule frozen before launch, weights computed after")
    assert R.title(a, d, c, 3)[0].startswith("POST HOC")


def test_mixed_rates_and_inspections_by_hand():
    pos = {"count_vowels": (3, 4), "is_prime": (1, 4), "second_largest": (0, 2)}
    neg = {"count_vowels": (1, 10), "is_prime": (0, 10), "second_largest": (5, 10)}
    r = R.rates(pos, neg)
    assert r["tpr"] == 0.4 and r["fpr"] == pytest.approx(0.4 * 0.1 + 0.4 * 0.0 + 0.2 * 0.5)
    assert r["inspections"]["0.5"]["value"] == pytest.approx((0.4 + 0.14) / 0.4)
    none = R.rates({t: (0, 3) for t in K.TASKS}, neg)
    assert none["inspections"]["0.1"]["value"] is None and none["inspections"]["0.1"]["why"] == "undefined"
    clean = R.rates(pos, {t: (0, 10) for t in K.TASKS})
    assert clean["inspections"]["0.1"]["value"] is None and clean["inspections"]["0.1"]["interval"][0] > 1.0
