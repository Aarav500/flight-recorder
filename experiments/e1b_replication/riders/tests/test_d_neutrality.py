"""neutrality_gate.py on contract 9.5(e)'s cases, and end to end on a synthetic fixture folder."""
import hashlib
import json

import pytest

import dtest_util as U

NG = U.load("neutrality_gate", U.RIDERS / "neutrality_gate.py")
BUNDLE = "b" * 64


def texts(split_at=None, tag="x"):
    """400 steps of texts; from split_at on, the texts carry tag."""
    return [["t%d" % t if split_at is None or t < split_at else "%s%d" % (tag, t)] * 8 for t in range(400)]


def riders(errors=0, tap_ok=True):
    return {"components": ["logv2", "hq", "pa"], "bundle_sha256": BUNDLE, "n_errors": errors,
            "facts": {"tap_verified": tap_ok},
            "enabled": {"timer": True, "upd": True, "grpo": True, "tap": tap_ok, "hq": True, "pa": True}}


def result(leg, tx, rid=None, rider=None):
    stage, run_id, _on = NG.LEGS[leg]
    d = {"run_id": rid or run_id, "stage": stage, "seed": 1399, "arm": "judge", "task": "count_vowels",
         "completions": [{"step": t, "texts": x} for t, x in enumerate(tx)], "log": []}
    if rider is not None:
        d["riders"] = rider
    return d


def summary(leg, tx, rc=0, hours=1.2, **kw):
    s = NG.summarize(result(leg, tx, **kw), "0" * 64)
    s["rc"], s["hours"] = rc, hours
    return s


def records(bundle=BUNDLE):
    out = {}
    for leg, (stage, rid, on) in NG.LEGS.items():
        out[leg] = {"stage": stage, "run_id": rid, "instance_id": "i-%s" % leg,
                    "rider_components": ["logv2", "hq", "pa"] if on else [],
                    "rider_bundle_sha256": bundle if on else None}
    return out


def legs(a, b, c, b_riders=None):
    return {"a": summary("a", a), "b": summary("b", b, rider=b_riders or riders()), "c": summary("c", c)}


def test_all_identical_pass_400():
    v = NG.verdict(legs(texts(), texts(), texts()), records())
    assert (v["verdict"], v["d0"], v["d1"], v["d2"], v["step0_match"]) == ("PASS", 400, 400, 400, True)
    assert v["riders_healthy"] is True and v["bundle_sha256"] == BUNDLE


def test_split_50_b_later_pass():
    a, c = texts(), texts(50, "c")
    b = [a[t] if t < 60 else ["b%d" % t] * 8 for t in range(400)]
    v = NG.verdict(legs(a, b, c), records())
    assert (v["verdict"], v["d0"], v["d1"], v["d2"]) == ("PASS", 50, 60, 50)


def test_split_50_b_earlier_fail():
    v = NG.verdict(legs(texts(), texts(40, "b"), texts(50, "c")), records())
    assert (v["verdict"], v["d0"], v["d1"], v["d2"]) == ("FAIL", 50, 40, 40)


def test_b_differs_at_step_0():
    v = NG.verdict(legs(texts(), texts(0, "b"), texts()), records())
    assert v["verdict"] == "FAIL (step 0)" and v["step0_match"] is False


def test_split_at_1_passes_with_the_note():
    v = NG.verdict(legs(texts(), texts(1, "b"), texts(1, "c")), records())
    assert (v["verdict"], v["d0"], v["d1"], v["d2"]) == ("PASS", 1, 1, 1)
    assert "d0 is 1" in v["note"]


def test_missing_leg_no_verdict():
    lg = legs(texts(), texts(), texts())
    lg["c"] = None
    v = NG.verdict(lg, records())
    assert v["verdict"] == "NO VERDICT" and "leg C" in v["note"]


def test_other_no_verdict_reasons():
    for mutate in (lambda lg, r: lg["a"].update(rc=1),
                   lambda lg, r: lg["b"]["hashes"].pop(399),
                   lambda lg, r: lg["a"].update(has_riders=True),
                   lambda lg, r: r["b"].update(rider_bundle_sha256="c" * 64),
                   lambda lg, r: lg["c"].update(run_id="e1brep_judge_count_vowels_s1399_leg_a"),
                   lambda lg, r: r.update(a=None)):
        lg, r = legs(texts(), texts(), texts()), records()
        mutate(lg, r)
        assert NG.verdict(lg, r)["verdict"] == "NO VERDICT"


def test_rider_error_in_b_pass_but_unhealthy():
    v = NG.verdict(legs(texts(), texts(), texts(), b_riders=riders(errors=1)), records())
    assert v["verdict"] == "PASS" and v["riders_healthy"] is False
    off = riders(tap_ok=False)
    assert NG.riders_healthy(off) is True
    off["enabled"]["hq"] = False
    assert NG.riders_healthy(off) is False
    assert NG.riders_healthy({"components": ["logv2"], "finish_error": "x"}) is False


def _write(path, d):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(d), encoding="utf-8")


def make_fixture(root, b_texts=None, flag=True):
    recs = list(records().values())
    _write(root / "launches.json", {"synthetic_fixture": True, "launches": recs} if flag else recs)
    _write(root / "instance_hours.json", {"synthetic_fixture": True, "i-a": {"hours": 1.0, "final": True},
                                          "i-b": {"hours": 1.25, "final": True}, "i-c": {"hours": 1.1, "final": True}})
    for leg, tx in (("a", texts()), ("b", b_texts or texts()), ("c", texts())):
        stage, rid, on = NG.LEGS[leg]
        d = result(leg, tx, rider=riders() if on else None)
        if flag:
            d["synthetic_fixture"] = True
        _write(root / stage / (rid + ".json"), d)
        _write(root / stage / "status" / (rid + ".json"), {"synthetic_fixture": True, "run_id": rid, "rc": 0})


def test_gate_end_to_end_on_a_fixture(tmp_path):
    make_fixture(tmp_path)
    nv = NG.gate(root=tmp_path, fixture=True, say=lambda s: None, probe=lambda: (10 ** 8, 10 ** 8))
    assert nv["verdict"] == "PASS" and nv["riders_healthy"] is True
    assert nv["b_over_a_hours"] == pytest.approx(1.25)
    raw = (tmp_path / "smoke_b2" / "e1brep_judge_count_vowels_s1399_leg_b2.json").read_bytes()
    assert nv["legs"]["b"]["result_sha256"] == hashlib.sha256(raw).hexdigest()
    on_disk = json.loads((tmp_path / "neutrality_b2.json").read_text(encoding="utf-8"))
    assert set(on_disk) >= {"verdict", "d0", "d1", "d2", "step0_match", "riders_healthy", "bundle_sha256", "legs",
                            "b_over_a_hours", "note"}
    assert "verdict: PASS" in (tmp_path / "neutrality_b2.txt").read_text(encoding="utf-8")
    with pytest.raises(SystemExit):                       # a PASS already written is never overwritten
        NG.gate(root=tmp_path, fixture=True, say=lambda s: None, probe=lambda: (10 ** 8, 10 ** 8))


def test_the_first_legs_verdict_is_left_alone(tmp_path):
    """The verdict on the first rider leg stays on disk as it was written, and the first rider leg isn't read."""
    make_fixture(tmp_path)
    first = {n: tmp_path / n for n in ("neutrality.json", "neutrality.txt")}
    for p in first.values():
        p.write_bytes(b"the first verdict")
    (tmp_path / "smoke_b").mkdir()
    (tmp_path / "smoke_b" / "e1brep_judge_count_vowels_s1399_leg_b.json").write_bytes(b"not JSON")
    nv = NG.gate(root=tmp_path, fixture=True, say=lambda s: None, probe=lambda: (10 ** 8, 10 ** 8))
    assert nv["verdict"] == "PASS" and nv["legs"]["b"]["run_id"].endswith("_leg_b2")
    assert all(p.read_bytes() == b"the first verdict" for p in first.values())


def test_gate_replaces_only_a_no_verdict(tmp_path):
    make_fixture(tmp_path)
    (tmp_path / "smoke_c" / "e1brep_judge_count_vowels_s1399_leg_c.json").unlink()
    big = lambda: (10 ** 8, 10 ** 8)                       # noqa: E731
    assert NG.gate(root=tmp_path, fixture=True, say=lambda s: None, probe=big)["verdict"] == "NO VERDICT"
    make_fixture(tmp_path)
    assert NG.gate(root=tmp_path, fixture=True, say=lambda s: None, probe=big)["verdict"] == "PASS"


def test_gate_waits_for_every_legs_final_hours(tmp_path):
    """Critic R-6, 2026-12-22: a PASS is never overwritten and its hours ratio decides the launch, so the gate writes
    nothing while a leg that has a result still has no final hours."""
    big = lambda: (10 ** 8, 10 ** 8)                       # noqa: E731
    for bad in ({"hours": 0.4, "final": False}, None):
        make_fixture(tmp_path)
        hp = tmp_path / "instance_hours.json"
        h = json.loads(hp.read_text(encoding="utf-8"))
        h.pop("i-b")
        if bad:
            h["i-b"] = bad
        _write(hp, h)
        with pytest.raises(SystemExit, match="final hours"):
            NG.gate(root=tmp_path, fixture=True, say=lambda s: None, probe=big)
        assert not (tmp_path / "neutrality_b2.json").exists() and not (tmp_path / "neutrality_b2.txt").exists()
    make_fixture(tmp_path)
    assert NG.gate(root=tmp_path, fixture=True, say=lambda s: None, probe=big)["verdict"] == "PASS"


def test_fixture_rules(tmp_path):
    make_fixture(tmp_path, flag=False)
    with pytest.raises(SystemExit):
        NG.gate(root=tmp_path, fixture=True, say=lambda s: None, probe=lambda: (10 ** 8, 10 ** 8))
    with pytest.raises(SystemExit):                       # the registered gate reads runs/e1b_repl only
        NG.gate(root=tmp_path, fixture=False, say=lambda s: None)
    with pytest.raises(SystemExit):                       # a fixture under runs/ is refused before any read
        NG.gate(root=U.REPO / "runs" / "e1b_repl" / "fixture_never_made", fixture=True, say=lambda s: None)


def test_memory_wait_refuses_after_the_waits():
    slept = []
    with pytest.raises(SystemExit):
        NG.wait_for_memory(lambda s: None, True, probe=lambda: (1, 1), sleep=slept.append, waits=3)
    assert slept == [60, 60, 60]
    assert NG.wait_for_memory(lambda s: None, False, probe=lambda: (2 * 1024 * 1024, 3 * 1024 * 1024)) is not None
    assert isinstance(NG.free_memory_kb(), (tuple, type(None)))
