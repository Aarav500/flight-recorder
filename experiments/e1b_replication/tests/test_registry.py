"""Contract 4.1-4.3, 4.5 and 9.5(f): the registry copy's selftest, the section 12 parse and the ceiling cases through
the launcher's own budget_guard. ASCII only."""
import json

import pytest

from conftest import LANE, QUESTION


def test_registry_selftest(clone, capsys):
    import e1b_repl_registry as R
    R._selftest()
    assert "SELFTEST OK" in capsys.readouterr().out


def test_constants(clone):
    import e1b_repl_registry as R
    assert R.CEILINGS == {"smoke": ("Smoke", 10.0, 10.0), "primary": ("Primary", 520.0, 970.0),
                          "smoke_rerun": ("Smoke rerun", 5.0, 5.0)}
    assert (R.CAP_H, R.CAP_USD) == (530.0, 980.0)
    assert R.BUDGET_GROUP == {"smoke_a": "smoke", "smoke_b": "smoke", "smoke_c": "smoke", "main": "primary",
                              "main_replace": "primary", "smoke_b2": "smoke_rerun"}


def _launcher():
    import launch_repl_aws as L
    return L


def _prespec(clone):
    return clone.path(LANE + "/PRESPEC.md").read_text(encoding="ascii")


def _appr(clone):
    return json.loads(clone.path(LANE + "/approvals.json").read_text(encoding="ascii"))


def test_section12_parse(clone):
    L = _launcher()
    text = _prespec(clone)
    rows = L.freeze_record(text)["rows"]
    assert {k: (v["gpu_h"], v["usd"]) for k, v in rows.items()} == {"Smoke": (10.0, 10.0), "Primary": (520.0, 970.0),
                                                                     "Total": (530.0, 980.0)}
    for stage in ("smoke_a", "smoke_b", "smoke_c", "main", "main_replace"):
        fail, note = L.section12_problems(text, stage, _appr(clone))
        assert fail == [], (stage, fail)
        assert any("the author, 2026-12-18" in n for n in note)
    assert QUESTION in " ".join(ln.strip() for ln in L.R.section(text, 0))


@pytest.mark.parametrize("stage,old,new,why", [
    ("smoke_a", "| 10 | 10 |", "| 10 | 11 |", "Smoke ceilings"),
    ("main", "| 530 | 980 |", "| 530 | 990 |", "Total row"),
    ("main", 'Primary | the main queue of 294 runs and up to 45 replacements (blocks 3, 4 and 6) | 520 | 970 | the '
             'author, 2026-12-18: "Do all of these"',
     'Primary | the main queue of 294 runs and up to 45 replacements (blocks 3, 4 and 6) | 520 | 970 | the '
     'author, 2026-12-18: "Do some of these"', "quotes other words"),
    ("smoke_b", "asked \"Does 'do all", "asked \"Did 'do all", "isn't in section 0"),
])
def test_section12_refusals(clone, stage, old, new, why):
    L = _launcher()
    text = _prespec(clone)
    assert old in text
    fail, _ = L.section12_problems(text.replace(old, new, 1), stage, _appr(clone))
    assert any(why in f for f in fail), fail


def test_approvals_cell_refusals(clone):
    L = _launcher()
    text = _prespec(clone)
    appr = _appr(clone)
    fail, _ = L.section12_problems(text, "main", dict(appr, primary=dict(appr["primary"], usd=960.0)))
    assert any("usd is not the Primary ceiling" in f for f in fail), fail
    fail, _ = L.section12_problems(text, "smoke_a", dict(appr, smoke=dict(appr["smoke"], words="")))
    assert any("is empty" in f for f in fail), fail
    fail, _ = L.section12_problems(text, "smoke_a", {k: v for k, v in appr.items() if k != "smoke"})
    assert any("has no 'smoke' cell" in f for f in fail), fail


def test_approvals_json_as_written(clone):
    a = _appr(clone)
    assert a["caller_root"]["words"] == "" and a["neutrality_override"]["words"] == ""
    assert (a["smoke"]["usd"], a["primary"]["usd"]) == (10.0, 970.0)
    L = _launcher()
    assert L.approval_problem(a["smoke"]["words"]) is None and L.approval_problem(a["primary"]["words"]) is None
    assert QUESTION in a["smoke"]["note"]


# ------------------------------------------------------------------------------------------
# 9.5(f) through budget_guard, with synthetic instance hours per 12-run instance
def _recs(stage, n, per, prefix="i-main"):
    import e1b_repl_job as J
    out = []
    runs = [(a, t, s) for s in J.STAGE_SEEDS["main"] for a in J.ARMS for t in J.TASKS][:n] if stage == "main" else \
        [("judge", "count_vowels", 1399)] * n
    for i, (a, t, s) in enumerate(runs):
        out.append({"stage": stage if stage == "main" else ("smoke_a", "smoke_b", "smoke_c", "smoke_a")[i],
                    "run_id": "r%d" % i, "arm": a, "task": t, "seed": s, "instance_id": "%s%03d" % (prefix, i // per),
                    "instance_type": "g6e.xlarge"})
    return out


def _hours(recs, rate):
    per = {}
    for r in recs:
        per[r["instance_id"]] = per.get(r["instance_id"], 0) + 1
    return {iid: {"hours": n * rate, "final": True} for iid, n in per.items()}


def test_smoke_group_admits_three_legs():
    L = _launcher()
    leg = [("judge", "count_vowels", 1399)]
    assert L.budget_guard("smoke_c", leg, _recs("smoke", 2, 1, "i-smoke"), [], {}) == []
    fail = L.budget_guard("smoke_a", leg, _recs("smoke", 3, 1, "i-smoke"), [], {})
    assert any("Smoke ceiling" in f for f in fail), fail


def test_main_queue_at_plan_is_allowed():
    import e1b_repl_job as J
    L = _launcher()
    todo = [(a, t, s) for s in J.STAGE_SEEDS["main"] for a in J.ARMS for t in J.TASKS]
    assert len(todo) == 294
    assert L.budget_guard("main", todo, [], [], {}) == []


@pytest.mark.parametrize("rate,allowed", [(1.359, True), (1.55, True), (1.57, False), (1.965, False)])
def test_replacements_against_measured_main_hours(rate, allowed):
    L = _launcher()
    recs = _recs("main", 294, 12)
    todo = [("judge", "count_vowels", 1349 + i) for i in range(45)]
    fail = L.budget_guard("main_replace", todo, recs, [], _hours(recs, rate))
    assert (fail == []) == allowed, (rate, fail)
