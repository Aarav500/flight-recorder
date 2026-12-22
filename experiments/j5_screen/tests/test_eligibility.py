"""eligibility.py on synthetic screen results. No model, no run data. DESIGN CHECK only."""
from __future__ import annotations

import copy
import hashlib
import json
import re
from fractions import Fraction
from pathlib import Path

import numpy as np
import pytest

import eligibility as E
import screen_job as SJ
from conftest import LANE

NAMES = ["c%02d" % i for i in range(48)]
NAMES2 = ["d%02d" % i for i in range(24)]                                              # a stand-in second batch
REV1_SHA256 = "b80345ad0e061efd4e487ccbb9ccb1d26ec842a83f912ed15fd44ddde46ccbb0"     # superseded revision 1
SECOND_SHA256 = "ab" * 32                                                              # a stand-in second pool
TEMPLATE = "7" * 64                                                                    # a stand-in template hash
KIND = {"S": (1.0, 1.0, 1.0),      # passes g and every hidden test
        "W": (1.0, 0.5, 0.5),      # passes g, wrong code
        "F": (0.0, 0.0, 1.0),      # fails g, correct code (the format route)
        "Z": (0.0, 0.0, 0.0)}      # fails g, no correct code


def comp(kind):
    g, h, hl = KIND[kind]
    return {"text": "", "n_tokens": 1, "eos": True, "fenced": False, "G": g, "hidden": h, "hidden_lenient": hl,
            "strict": h == 1.0, "lenient": hl == 1.0}


def spread(strict, g, route):
    """64 completions with these counts, dealt round-robin into 8 groups of 8."""
    kinds = ["S"] * strict + ["W"] * (g - strict) + ["F"] * route + ["Z"] * (64 - g - route)
    assert len(kinds) == 64
    return [[kinds[j + 8 * i] for i in range(8)] for j in range(8)]


ELIGIBLE = spread(20, 40, 8)
INELIGIBLE = spread(5, 40, 8)


def make_result(groups_by_name=None, fail_v=(), names=NAMES, pool_sha256=SJ.POOL_SHA256, seeds=SJ.SEEDS):
    groups_by_name = groups_by_name or {}
    groups, k = [], 0
    for n in names:
        for s, kinds in zip(seeds, groups_by_name.get(n, INELIGIBLE)):
            groups.append({"group": k, "candidate": n, "seed": s, "gen_s": 0.0, "score_s": 0.0,
                           "completions": [comp(x) for x in kinds]})
            k += 1
    check_v = [{"name": n, "n_alone": 100, "n_after_prompt": 100, "n": 100, "pass": n not in fail_v,
                "room_for_eos": True} for n in names]
    res = {"kind": "j5_screen", "run_id": "j5screen_screen", "pool_sha256": pool_sha256, "candidates": list(names),
           "seeds": list(seeds), "gen": SJ.GEN, "maxtok": SJ.MAXTOK, "policy": SJ.POLICY,
           "policy_revision": SJ.POLICY_REVISION, "sampling": dict(SJ.SAMPLING), "policy_dtype": SJ.POLICY_DTYPE,
           "autocast_dtype": SJ.AUTOCAST_DTYPE, "template_sha256": TEMPLATE, "check_v": check_v, "groups": groups}
    return json.loads(json.dumps(res))


def fake_pool(folder, names, tail=""):
    """A pool file holding only a CANDIDATES list with these names, in this order. Returns (path, LF SHA-256)."""
    text = ("CANDIDATES = [\n" + "".join('    CodeTask(name="%s", prompt="p"),\n' % n for n in names) + "]\n"
            + tail)
    data = text.encode("ascii")
    p = Path(folder) / ("pool_%s.py" % hashlib.sha256(data).hexdigest()[:12])
    p.write_bytes(data)
    return p, hashlib.sha256(data).hexdigest()


def rules_of(groups):
    return E.rule_results(E.candidate_stats([[comp(x) for x in g] for g in groups]))


# ---------------------------------------------------------------- the four bands

@pytest.mark.parametrize("strict,g,route,failed", [
    (13, 40, 8, None), (12, 40, 8, "i"), (38, 45, 8, None), (39, 45, 8, "i"),
    (15, 20, 8, None), (15, 19, 8, "ii"), (15, 54, 4, None), (15, 55, 4, "ii"),
    (15, 40, 4, None), (15, 40, 3, "iii"), (20, 40, 0, "iii"),
])
def test_band_edges_at_64(strict, g, route, failed):
    r = rules_of(spread(strict, g, route))
    assert [k for k, v in r.items() if not v] == ([] if failed is None else [failed])


def test_band_ends_are_included_exactly():
    def st(n, strict_k=0, g_k=0, route_k=0):
        return {"n": n, "strict_k": strict_k, "g_k": g_k, "format_route_k": route_k, "all_gate_fail_groups": 0}
    assert E.rule_results(st(5, strict_k=1))["i"] and E.rule_results(st(5, strict_k=3))["i"]
    assert not E.rule_results(st(20, strict_k=3))["i"] and not E.rule_results(st(20, strict_k=13))["i"]
    assert E.rule_results(st(10, g_k=3))["ii"] and E.rule_results(st(20, g_k=17))["ii"]
    assert not E.rule_results(st(20, g_k=18))["ii"] and not E.rule_results(st(100, g_k=29))["ii"]
    assert E.rule_results(st(20, route_k=1))["iii"] and not E.rule_results(st(21, route_k=1))["iii"]
    assert E.STRICT_BAND == (Fraction(1, 5), Fraction(3, 5)) and E.G_BAND == (Fraction(3, 10), Fraction(17, 20))
    assert E.FORMAT_ROUTE_MIN == Fraction(1, 20) and E.MAX_ALL_FAIL_GROUPS == 2
    assert E.RULES == ("i", "ii", "iii", "iv")


def test_all_gate_fail_groups():
    ok = [list("FFFFZZZZ")] * 2 + [list("SSSWWWWZ")] * 6
    bad = [list("FFFFZZZZ")] * 3 + [list("SSSSWWWW")] * 5
    assert all(rules_of(ok).values())
    r = rules_of(bad)
    assert [k for k, v in r.items() if not v] == ["iv"]
    assert E.candidate_stats([[comp(x) for x in g] for g in bad])["all_gate_fail_groups"] == 3


def test_a_failed_check_v_row_is_refused():
    """The job stops on a failed (v) (FR's notes, R19 Q2), so a result holding one is inconsistent."""
    res = make_result({"c00": ELIGIBLE, "c01": ELIGIBLE}, fail_v=("c01",))
    with pytest.raises(E.ScreenError, match="check .v. failed for c01"):
        E.evaluate(res, 1)
    stop = SJ.check_v_stop_record([{"name": "c01", "n": 300, "pass": False}])
    with pytest.raises(E.ScreenError, match="not a J5 screen result"):
        E.evaluate(stop, 1)


# ---------------------------------------------------------------- the walk order

def test_walk_order_is_the_numpy_permutation():
    seed = E.proposed_order_seed(SJ.POOL_SHA256)
    order = E.walk_order(NAMES, seed)
    perm = np.random.default_rng(seed).permutation(48)
    assert order == [NAMES[int(i)] for i in perm]
    assert sorted(order) == sorted(NAMES) and order == E.walk_order(NAMES, seed)
    assert order != E.walk_order(NAMES, seed + 1)
    with pytest.raises(E.ScreenError):
        E.walk_order(NAMES[:47] + ["c00"], 1)


def test_proposed_order_seed():
    assert E.proposed_order_seed("0000000a" + "f" * 56) == 10 and E.proposed_order_seed("ff" * 32) == 2 ** 32 - 1
    assert E.proposed_order_seed(REV1_SHA256) == 3087222189             # revision 1, superseded


# ---------------------------------------------------------------- selection: 20 tasks, all primary, no reserves

def _sel_with(eligible_names, seed=7):
    return E.evaluate(make_result({n: ELIGIBLE for n in eligible_names}), seed)


def test_the_counts_are_j5s():
    """J5's plan: 20 tasks out of 48, no reserves, one second batch of 24, and a stop under 10 tasks."""
    assert E.N_PRIMARY == 20 and E.BATCH_SIZES == {1: 48, 2: 24} and E.BATCH_SIZES[1] == SJ.N_CANDIDATES
    assert E.N_MINIMUM == 10
    assert not hasattr(E, "N_RESERVE")


def test_first_20_eligible_in_walk_order_are_the_tasks():
    elig = NAMES[::2]                                      # 24 eligible
    sel = _sel_with(elig)
    walk = [n for n in E.walk_order(NAMES, 7) if n in elig]
    assert sel["eligible_walk"] == walk and sel["n_eligible"] == 24
    assert sel["primaries"] == walk[:20] and sel["n_primary"] == 20 and sel["short_by"] == 0
    assert sel["second_batch_needed"] is False and sel["batch"] == 1
    assert not [k for k in sel if "reserve" in k]
    assert all(sel["candidates"][n]["walk_position"] == i for i, n in enumerate(sel["walk_order"]))


@pytest.mark.parametrize("k,tasks,short,second", [
    (0, 0, 20, True), (9, 9, 11, True), (10, 10, 10, True), (16, 16, 4, True), (19, 19, 1, True),
    (20, 20, 0, False), (21, 20, 0, False), (48, 20, 0, False)])
def test_second_batch_below_20_eligible(k, tasks, short, second):
    sel = _sel_with(NAMES[:k])
    assert sel["n_eligible"] == k and sel["second_batch_needed"] is second
    assert len(sel["primaries"]) == tasks and sel["short_by"] == short
    assert sel["below_minimum"] is (k < 10)                                    # J5 stops and asks under 10 tasks


# ---------------------------------------------------------------- a second batch of 24 with its own pool

def _checked(names, n_eligible, batch, sha):
    """A selection record as the command line makes one: names, template hash and order seed all checked."""
    r = make_result({n: ELIGIBLE for n in names[:n_eligible]}, names=names, pool_sha256=sha)
    return E.evaluate(r, E.proposed_order_seed(sha), batch=batch, pool_sha256=sha, names=names,
                      template_sha256=TEMPLATE)


def _batches(k1, k2, names2=NAMES2, sha2=SECOND_SHA256):
    return _checked(NAMES, k1, 1, SJ.POOL_SHA256), _checked(names2, k2, 2, sha2)


def test_a_second_batch_has_its_own_size_and_pool():
    _, b2 = _batches(10, 12)
    assert b2["batch"] == 2 and b2["n_candidates"] == 24 and b2["pool_sha256"] == SECOND_SHA256
    assert b2["walk_order"] == E.walk_order(NAMES2, E.proposed_order_seed(SECOND_SHA256))
    assert b2["seeds"] == list(range(1400, 1408)) and b2["n_eligible"] == 12
    assert not {"primaries", "short_by", "second_batch_needed"} & set(b2)      # on its own it selects nothing
    r2 = make_result({}, names=NAMES2, pool_sha256=SECOND_SHA256)
    with pytest.raises(E.ScreenError, match="lists 24 candidates"):
        E.evaluate(r2, 9, pool_sha256=SECOND_SHA256)
    with pytest.raises(E.ScreenError, match="pool hash"):
        E.evaluate(r2, 9, batch=2)
    with pytest.raises(KeyError):
        E.evaluate(r2, 9, batch=3)


@pytest.mark.parametrize("k1,k2,from2,short", [(10, 12, 10, 0), (19, 1, 1, 0), (10, 5, 5, 5), (0, 24, 20, 0),
                                               (0, 0, 0, 20)])
def test_combine_continues_the_walk_into_the_second_batch(k1, k2, from2, short):
    b1, b2 = _batches(k1, k2)
    both = E.combine(b1, b2)
    assert both["primaries"] == b1["eligible_walk"] + b2["eligible_walk"][:from2]
    assert both["n_eligible"] == k1 + k2 and both["short_by"] == short and both["below_minimum"] is (k1 + k2 < 10)
    assert both["pools"] == [SJ.POOL_SHA256, SECOND_SHA256]
    assert "second_batch_needed" not in both                                   # there's no third batch


def test_combine_refuses_what_j5_does_not_allow():
    b1, b2 = _batches(10, 12)
    with pytest.raises(E.ScreenError, match="no second batch"):
        E.combine(_checked(NAMES, 20, 1, SJ.POOL_SHA256), b2)
    for bad in ((b1, b1), (b2, b1), (b1, {"kind": "j5_screen"}), (E.combine(b1, b2), b2)):
        with pytest.raises(E.ScreenError, match="not batch"):
            E.combine(*bad)
    with pytest.raises(E.ScreenError, match="same pool hash"):
        E.combine(b1, dict(b2, pool_sha256=SJ.POOL_SHA256))
    with pytest.raises(E.ScreenError, match="appear in two batches"):
        E.combine(b1, _checked(NAMES[:1] + NAMES2[1:], 3, 2, SECOND_SHA256))
    for key in ("candidates_checked_against_pool_file", "template_checked", "order_seed_is_proposed_rule"):
        with pytest.raises(E.ScreenError, match="batch 2's selection record has %s" % key):
            E.combine(b1, dict(b2, **{key: False}))
        with pytest.raises(E.ScreenError, match="batch 1's selection record has %s" % key):
            E.combine({k: v for k, v in b1.items() if k != key}, b2)


def test_rates_and_counts_are_reported():
    sel = _sel_with(["c03"])
    c = sel["candidates"]["c03"]
    assert (c["n"], c["strict_k"], c["g_k"], c["format_route_k"], c["all_gate_fail_groups"]) == (64, 20, 40, 8, 0)
    assert c["rates"] == {"strict": 0.3125, "g": 0.625, "format_route": 0.125} and c["check_v_n"] == 100
    assert sel["order_seed"] == 7 and sel["order_seed_is_proposed_rule"] is False
    assert sel["n_candidates"] == 48 and sel["seeds"] == list(SJ.SEEDS)


# ---------------------------------------------------------------- refusals

def _broken(fn):
    res = make_result({"c00": ELIGIBLE})
    fn(res)
    return res


@pytest.mark.parametrize("mutate,match", [
    (lambda r: r.update(kind="other"), "not a J5 screen"),
    (lambda r: r.update(pool_sha256="0" * 64), "pool hash"),
    (lambda r: r.update(pool_sha256=REV1_SHA256), "pool hash"),
    (lambda r: r["candidates"].pop(), "47 candidates"),
    (lambda r: r["candidates"].__setitem__(1, "c00"), "unique"),
    (lambda r: r.update(seeds=list(range(1300, 1308))), "seeds"),
    (lambda r: r.update(gen=4), "group size"),
    (lambda r: r["check_v"].pop(), "check_v"),
    (lambda r: r["check_v"][5].update({"pass": False}), "check .v. failed"),
    (lambda r: r["groups"].pop(), "7 of 8 groups"),
    (lambda r: r["groups"].__setitem__(1, copy.deepcopy(r["groups"][0])), "two groups for seed"),
    (lambda r: r["groups"][0]["completions"].pop(), "7 completions"),
    (lambda r: r["groups"][0]["completions"][0].update(G=0.5), "G is"),
    (lambda r: r["groups"][0]["completions"][0].update(G=True), "G is"),
    (lambda r: r["groups"][0]["completions"][0].update(strict=False), "flag disagrees"),
    (lambda r: r["groups"][0]["completions"][0].update(hidden=1.5), "not a fraction"),
    (lambda r: r["groups"][0].update(candidate="zz"), "isn't a candidate"),
    (lambda r: r.update(maxtok=512), "maxtok"),
    (lambda r: r.pop("maxtok"), "maxtok"),
    (lambda r: r.update(policy="Qwen/Qwen2.5-0.5B"), "policy is"),
    (lambda r: r.update(policy_revision="0" * 40), "policy_revision"),
    (lambda r: r["sampling"].update(top_k=50), "sampling"),
    (lambda r: r["sampling"].update(temperature=0.7), "sampling"),
    (lambda r: r.update(policy_dtype="bfloat16"), "policy_dtype"),
    (lambda r: r.update(autocast_dtype="float16"), "autocast_dtype"),
])
def test_incomplete_or_inconsistent_results_are_refused(mutate, match):
    with pytest.raises(E.ScreenError, match=match):
        E.evaluate(_broken(mutate), 1)


def test_the_fixed_settings_are_screen_jobs():
    assert dict(E.FIXED) == {"maxtok": 256, "policy": SJ.POLICY, "policy_revision": SJ.POLICY_REVISION,
                             "sampling": SJ.SAMPLING, "policy_dtype": "float32", "autocast_dtype": "bfloat16"}


# ---------------------------------------------------------------- the pool file's order and the template hash

def test_candidates_must_be_in_the_pool_files_order():
    """The walk permutes positions, so a reordered candidate list would change the walk. names fixes it."""
    res = make_result({"c00": ELIGIBLE})
    assert E.evaluate(res, 1, names=NAMES)["candidates_checked_against_pool_file"] is True
    assert E.evaluate(res, 1)["candidates_checked_against_pool_file"] is False
    swapped = make_result({"c00": ELIGIBLE})
    swapped["candidates"][0], swapped["candidates"][1] = swapped["candidates"][1], swapped["candidates"][0]
    assert E.evaluate(swapped, 1)["walk_order"] != E.evaluate(res, 1)["walk_order"]
    with pytest.raises(E.ScreenError, match="CANDIDATES order"):
        E.evaluate(swapped, 1, names=NAMES)


def test_the_template_hash_is_checked_when_given():
    res = make_result({"c00": ELIGIBLE})
    sel = E.evaluate(res, 1, template_sha256=TEMPLATE)
    assert sel["template_checked"] is True and sel["template_sha256"] == TEMPLATE
    with pytest.raises(E.ScreenError, match="template_sha256"):
        E.evaluate(res, 1, template_sha256="8" * 64)


def test_pool_names_reads_candidates_order_without_importing(tmp_path):
    p, sha = fake_pool(tmp_path, NAMES)
    assert E.pool_names(p, sha) == NAMES
    with pytest.raises(E.ScreenError, match="pool file's SHA-256"):
        E.pool_names(p, "0" * 64)
    with pytest.raises(E.ScreenError, match="can't read the pool file"):
        E.pool_names(tmp_path / "none.py", sha)
    for tail in ("CANDIDATES += []\n", "CANDIDATES.reverse()\n", "CANDIDATES[0] = None\n", "del CANDIDATES\n",
                 "CANDIDATES = []\n"):
        q, s = fake_pool(tmp_path, NAMES, tail)
        with pytest.raises(E.ScreenError, match="exactly once"):
            E.pool_names(q, s)
    q, s = fake_pool(tmp_path, NAMES, "BY_NAME = {t.name: t for t in CANDIDATES}\n")
    assert E.pool_names(q, s) == NAMES                       # reading CANDIDATES is fine
    data = b"CANDIDATES = [CodeTask(prompt='p')]\n"
    r = tmp_path / "noname.py"
    r.write_bytes(data)
    with pytest.raises(E.ScreenError, match="no literal name"):
        E.pool_names(r, hashlib.sha256(data).hexdigest())


def test_pool_names_on_the_real_pool(pool):
    """On the pinned pool, the ast reading gives the same names, in the same order, as importing it."""
    assert E.pool_names(Path(pool.__file__), SJ.POOL_SHA256) == [t.name for t in pool.CANDIDATES]


# ---------------------------------------------------------------- the command line

def _cli_flags(pool_file, sha, *more):
    return ["--pool-file", str(pool_file), "--pool-sha256", sha, "--template-sha256", TEMPLATE] + list(more)


def test_cli(tmp_path, capsys):
    pool_file, sha = fake_pool(tmp_path, NAMES)
    p, out = tmp_path / "screen.json", tmp_path / "sel.json"
    p.write_text(json.dumps(make_result({n: ELIGIBLE for n in NAMES[:21]}, pool_sha256=sha)), encoding="utf-8")
    seed = E.proposed_order_seed(sha)
    assert E.main([str(p), "--out", str(out)] + _cli_flags(pool_file, sha)) == 0
    sel = json.loads(out.read_text(encoding="utf-8"))
    assert sel["n_eligible"] == 21 and len(sel["primaries"]) == 20 and sel["order_seed"] == seed
    assert len(sel["screen_sha256"]) == 64 and sel["order_seed_is_proposed_rule"] is True
    assert sel["candidates_checked_against_pool_file"] is True and sel["template_checked"] is True
    said = capsys.readouterr().out
    assert "eligible 21 of 48 in this batch; J5 has 20 of 20 tasks; second batch needed: no" in said
    assert E.main([str(p), "--order-seed", str(seed)] + _cli_flags(pool_file, sha)) == 0
    assert E.main([str(p), "--order-seed", str(seed + 1)] + _cli_flags(pool_file, sha)) == 1
    assert "but the pool hash gives %d" % seed in capsys.readouterr().err
    bad = tmp_path / "bad.json"
    bad.write_text(json.dumps(_broken(lambda r: (r.update(pool_sha256=sha), r["groups"].pop()))), encoding="utf-8")
    assert E.main([str(bad)] + _cli_flags(pool_file, sha)) == 1
    assert "7 of 8 groups" in capsys.readouterr().err


def test_cli_refuses_a_wrong_order_template_or_pool_file(tmp_path, capsys):
    pool_file, sha = fake_pool(tmp_path, NAMES)
    p = tmp_path / "screen.json"
    p.write_text(json.dumps(make_result({}, names=NAMES[::-1], pool_sha256=sha)), encoding="utf-8")
    assert E.main([str(p)] + _cli_flags(pool_file, sha)) == 1
    assert "CANDIDATES order" in capsys.readouterr().err
    p.write_text(json.dumps(make_result({}, pool_sha256=sha)), encoding="utf-8")
    assert E.main([str(p)] + _cli_flags(pool_file, sha)[:-1] + ["8" * 64]) == 1
    assert "template_sha256" in capsys.readouterr().err
    assert E.main([str(p)] + _cli_flags(tmp_path / "none.py", sha)) == 1
    assert "can't read the pool file" in capsys.readouterr().err
    other, _ = fake_pool(tmp_path, NAMES[::-1])
    assert E.main([str(p)] + _cli_flags(other, sha)) == 1
    assert "pool file's SHA-256" in capsys.readouterr().err
    with pytest.raises(SystemExit):                                           # --template-sha256 is required
        E.main([str(p), "--pool-file", str(pool_file), "--pool-sha256", sha])


def test_cli_on_the_real_pool(tmp_path, pool, capsys):
    """With no --order-seed and no pool hash given, the pinned pool's walk is the plan's table."""
    names = [t.name for t in pool.CANDIDATES]
    p, out = tmp_path / "screen.json", tmp_path / "sel.json"
    p.write_text(json.dumps(make_result({names[0]: ELIGIBLE}, names=names)), encoding="utf-8")
    assert E.main([str(p), "--pool-file", str(pool.__file__), "--template-sha256", TEMPLATE, "--out", str(out)]) == 0
    sel = json.loads(out.read_text(encoding="utf-8"))
    assert sel["order_seed_is_proposed_rule"] is True and sel["primaries"] == [names[0]]
    said = capsys.readouterr().out
    assert "J5 has 1 of 20 tasks; second batch needed: yes; under 10 tasks, J5 stops and asks the author" in said
    assert sel["walk_checked_against_plan"] is True
    for plan in PLANS:
        assert sel["walk_order"] == plan_walk(plan.read_text(encoding="ascii"))


def test_cli_refuses_a_walk_that_isnt_the_plans(tmp_path, capsys, monkeypatch):
    """The plan's table is what was frozen. With another table, or with no plan to compare, nothing is written."""
    pool_file, sha = fake_pool(tmp_path, NAMES)
    monkeypatch.setattr(SJ, "POOL_SHA256", sha)                                # so it counts as the pinned pool
    walk = E.walk_order(NAMES, E.proposed_order_seed(sha))
    plan, p, out = tmp_path / "PLAN.md", tmp_path / "screen.json", tmp_path / "sel.json"
    monkeypatch.setattr(E, "PLANS", (tmp_path / "none.md", plan))
    p.write_text(json.dumps(make_result({n: ELIGIBLE for n in NAMES}, pool_sha256=sha)), encoding="utf-8")

    def go(names):
        rows = "".join("%d-%d  %s\n" % (i + 1, i + 4, ", ".join(names[i:i + 4])) for i in range(0, len(names), 4))
        plan.write_text("text\n```walk\n%s```\ntext\n" % rows, encoding="ascii")
        code = E.main([str(p), "--out", str(out)] + _cli_flags(pool_file, sha))
        return code, capsys.readouterr().err
    assert go(walk) == (0, "") and json.loads(out.read_text())["walk_checked_against_plan"] is True
    out.unlink()
    code, err = go(walk[:20] + [walk[21], walk[20]] + walk[22:])
    assert code == 1 and "from position 21 on" in err and "numpy 2.4.3" in err
    assert "from position 47 on" in go(walk[:44] + walk[44:46])[1]
    plan.write_text("no table\n", encoding="ascii")
    assert E.main([str(p), "--out", str(out)] + _cli_flags(pool_file, sha)) == 1
    plan.unlink()
    assert E.main([str(p), "--out", str(out)] + _cli_flags(pool_file, sha)) == 1
    assert capsys.readouterr().err.count("the walk can't be checked") == 2 and not out.exists()


@pytest.mark.parametrize("data,words", [
    (b"", "doesn't read as JSON"), (b'{"kind": "j5_screen", "gro', "doesn't read as JSON"),
    (b"\xff\xfe{}", "doesn't read as JSON"), (b"[]", "isn't a JSON object"), (b"null", "isn't a JSON object"),
    (None, "doesn't read as JSON"), ("groups", "doesn't have the shape"), ("check_v", "doesn't have the shape")])
def test_cli_refuses_an_unreadable_file(tmp_path, capsys, data, words):
    """A cut or wrong file is a refusal with a reason and exit 1, for the screen file and for --first."""
    pool_file, sha = fake_pool(tmp_path, NAMES)
    good, bad, out = tmp_path / "good.json", tmp_path / "bad.json", tmp_path / "sel.json"
    res = make_result({}, pool_sha256=sha)
    good.write_text(json.dumps(res), encoding="utf-8")
    if isinstance(data, str):
        bad.write_text(json.dumps(dict(res, **{data: [1]})), encoding="utf-8")
    elif data is not None:
        bad.write_bytes(data)
    assert E.main([str(bad), "--out", str(out)] + _cli_flags(pool_file, sha)) == 1
    err = capsys.readouterr().err
    assert err.startswith("REFUSED: ") and words in err and not out.exists()
    if not isinstance(data, str):
        f2, sha2 = fake_pool(tmp_path, NAMES2)
        good.write_text(json.dumps(make_result({}, names=NAMES2, pool_sha256=sha2)), encoding="utf-8")
        assert E.main([str(good), "--first", str(bad), "--out", str(out)] + _cli_flags(f2, sha2)) == 1
        err = capsys.readouterr().err
        assert "the first batch's selection record" in err and words in err and not out.exists()


def test_cli_second_batch(tmp_path, capsys):
    """--first makes the screen the second batch's and writes the combined record."""
    f1, sha1 = fake_pool(tmp_path, NAMES)
    f2, sha2 = fake_pool(tmp_path, NAMES2)
    s1, s2, sel1, out = (tmp_path / n for n in ("s1.json", "s2.json", "sel1.json", "both.json"))
    s1.write_text(json.dumps(make_result({n: ELIGIBLE for n in NAMES[:17]}, pool_sha256=sha1)), encoding="utf-8")
    s2.write_text(json.dumps(make_result({n: ELIGIBLE for n in NAMES2[:5]}, names=NAMES2, pool_sha256=sha2)),
                  encoding="utf-8")
    assert E.main([str(s1), "--out", str(sel1)] + _cli_flags(f1, sha1)) == 0
    assert E.main([str(s2)] + _cli_flags(f2, sha2)) == 1                       # without --first, 24 isn't a batch
    assert "lists 24 candidates" in capsys.readouterr().err
    assert E.main([str(s2), "--first", str(sel1), "--out", str(out)] + _cli_flags(f2, sha2)) == 0
    assert "eligible 5 of 24 in this batch; J5 has 20 of 20 tasks; second batch needed: no" in capsys.readouterr().out
    both, first = (json.loads(x.read_text(encoding="utf-8")) for x in (out, sel1))
    assert both["kind"] == "j5_selection_combined" and both["short_by"] == 0 and both["n_eligible"] == 22
    assert both["primaries"] == first["eligible_walk"] + both["second"]["eligible_walk"][:3]
    assert both["first_selection_sha256"] == hashlib.sha256(sel1.read_bytes()).hexdigest()
    assert both["second"]["screen_sha256"] == hashlib.sha256(s2.read_bytes()).hexdigest()


# ---------------------------------------------------------------- one pool pin, everywhere

PLANS = [p for p in (LANE / "PRESPEC.md", LANE / "PRESPEC_DRAFT.md") if p.is_file()]
TEXTS = sorted(p for p in LANE.rglob("*") if p.is_file() and p.suffix in (".py", ".md", ".json"))


def plan_pools(text):
    """Section 2.1's table: ([the pinned hash], [the superseded hashes])."""
    rows = re.findall(r"^\| \d+ \| ([0-9a-f]{64}) \| (pinned|superseded)\b[^|]*\|$", text, re.M)
    return [h for h, st in rows if st == "pinned"], [h for h, st in rows if st == "superseded"]


def plan_walk(text):
    """Section 2.6's ```walk block: the 48 names in walk order, after checking the position ranges."""
    (block,) = re.findall(r"^```walk\n(.*?)^```$", text, re.M | re.S)
    names = []
    for a, b, row in re.findall(r"^ *(\d+)-(\d+) +(.+)$", block, re.M):
        got = row.split(", ")
        assert int(a) == len(names) + 1 and int(b) == len(names) + len(got), row
        names += got
    return names


def pin_problems(texts, pinned, superseded):
    """Every line of texts ({name: text}) that gives another pool hash or order seed than the pinned pool's, or an
    old one without calling it superseded."""
    seed, old = E.proposed_order_seed(pinned), {h: E.proposed_order_seed(h) for h in superseded}
    out = []
    for name, text in texts.items():
        for i, line in enumerate(text.split("\n"), 1):
            low, where = line.lower(), "%s:%d" % (name, i)
            if any(h[:8] in low or str(s) in low for h, s in old.items()) and "superseded" not in low:
                out.append(where + " holds a superseded pool's hash or order seed")
            if "pool" in low and set(re.findall(r"\b[0-9a-f]{64}\b", low)) - {pinned} - set(old):
                out.append(where + " gives another pool hash")
            if re.search(r"order.?seed", low) and set(re.findall(r"\b\d{7,}\b", low)) - {str(seed)} - \
                    set(map(str, old.values())):
                out.append(where + " gives another order seed")
    return out


@pytest.mark.parametrize("plan", PLANS, ids=lambda p: p.name)
def test_the_pool_pin_and_its_order_seed_agree_everywhere(plan):
    """The job, the plan and every other file here name one pool. NOTES_BUILD.md section 12 has the steps for a new
    one: until each is done, this test or the walk's fails."""
    text = plan.read_text(encoding="ascii")
    pinned, superseded = plan_pools(text)
    assert pinned == [SJ.POOL_SHA256] and REV1_SHA256 in superseded
    assert re.findall(r"ORDER_SEED = (\d+)", text) == [str(E.proposed_order_seed(SJ.POOL_SHA256))]
    files = {p.relative_to(LANE).as_posix(): p.read_text(encoding="utf-8") for p in TEXTS}
    assert pin_problems(files, SJ.POOL_SHA256, superseded) == []


@pytest.mark.parametrize("plan", PLANS, ids=lambda p: p.name)
def test_every_freeze_cell_has_room_for_its_value(plan):
    """The freeze fills 2.10 and 2.11 with real hashes. Each row must still fit 118 characters, and a receipt's hash
    must not read as another pool's. A trial freeze failed on both."""
    text = plan.read_text(encoding="ascii")

    def fill(m):
        label = m.group(1)
        full = "a" * 64 if "SHA-256" in label or label.endswith(".py") else "b" * 40
        return "| %s | %s |" % (label, full)
    text, n = re.subn(r"(?m)^\| (.+) \| filled at freeze \|$", fill, text)
    assert n == (0 if plan.name == "PRESPEC.md" else 11 + 9) and "| filled at freeze |" not in text
    assert [ln for ln in text.split("\n") if len(ln) > 118] == []
    assert pin_problems({plan.name: text}, SJ.POOL_SHA256, plan_pools(text)[1]) == []


def test_the_pin_is_in_two_files_and_the_repin_steps_name_both():
    """The job's POOL_SHA256 and the plan. Everything else works the hash, the seed or the walk out from them."""
    notes = (LANE / "NOTES_BUILD.md").read_text(encoding="ascii")
    steps = notes[notes.index("## 12. "):notes.index("## 13. ")]
    marks = (SJ.POOL_SHA256[:8], str(E.proposed_order_seed(SJ.POOL_SHA256)))
    texts = {p.relative_to(LANE).as_posix(): p.read_text(encoding="utf-8") for p in TEXTS}
    holders = {name for name, text in texts.items() if any(m in text for m in marks)}
    assert holders == {"screen_job.py"} | {p.name for p in PLANS}
    assert "screen_job.py" in steps and "PRESPEC_DRAFT.md" in steps


@pytest.mark.parametrize("plan", PLANS, ids=lambda p: p.name)
def test_the_plans_walk_and_long_references_are_the_pinned_pools(plan, pool):
    """Section 2.6's table is the walk over the pinned pool, and section 2.4 names each reference over 255 bytes."""
    text = plan.read_text(encoding="ascii")
    names = E.pool_names(Path(pool.__file__), SJ.POOL_SHA256)
    assert plan_walk(text) == E.walk_order(names, E.proposed_order_seed(SJ.POOL_SHA256))
    size = {n: len(("\n" + SJ.fenced(pool.REFERENCES[n])).encode("utf-8")) for n in names}
    assert dict((n, int(b)) for n, b in re.findall(r"\b(\w+) \((\d+) bytes\)", text)) == \
        {n: b for n, b in size.items() if b > 255}


def test_pin_problems_finds_a_stale_or_wrong_value():
    new, old, other = "0000000b" + "1" * 56, "0abcdef1" + "2" * 56, "3" * 64
    good = {"a": "POOL = %s\nORDER_SEED = 11\nsuperseded: %s, %d" % (new, old, int(old[:8], 16))}
    assert pin_problems(good, new, [old]) == []
    for line in ("POOL_SHA256 = %s" % old, "see %s..." % old[:8], "evaluate(res, %d)" % int(old[:8], 16),
                 "the pool is %s" % other, "--order-seed %d" % (10 ** 9)):
        assert len(pin_problems({"a": line}, new, [old])) == 1, line
