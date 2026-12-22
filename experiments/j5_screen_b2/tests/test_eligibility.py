"""Batch 1's frozen eligibility.py on made-up results of this batch. No model, no run data, no real rate or count.
DESIGN CHECK only.

These are the frozen suite's tests with this batch's 24 names, its pool hash and batch=2. FIRST_SHA256, FIRST and
every count below are made up."""
from __future__ import annotations

import copy
import hashlib
import json
import re
from fractions import Fraction
from pathlib import Path

import numpy as np
import pytest

from conftest import E, LANE, PINNED, SJ, TEST_POOL, L

NAMES = ["d%02d" % i for i in range(24)]                                               # this batch
FIRST = ["c%02d" % i for i in range(48)]                                               # a stand-in first batch
FIRST_SHA256 = "cd" * 32                                                               # a stand-in first pool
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
    res = {"kind": "j5_screen", "run_id": L.RUN_ID, "pool_sha256": pool_sha256, "candidates": list(names),
           "seeds": list(seeds), "gen": SJ.GEN, "maxtok": SJ.MAXTOK, "policy": SJ.POLICY,
           "policy_revision": SJ.POLICY_REVISION, "sampling": dict(SJ.SAMPLING), "policy_dtype": SJ.POLICY_DTYPE,
           "autocast_dtype": SJ.AUTOCAST_DTYPE, "template_sha256": TEMPLATE, "check_v": check_v, "groups": groups}
    return json.loads(json.dumps(res))


def evaluate(res, seed, **kw):
    """eligibility.py's evaluate() as its command line calls it for a second batch."""
    return E.evaluate(res, seed, batch=2, **dict({"pool_sha256": SJ.POOL_SHA256}, **kw))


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
    res = make_result({"d00": ELIGIBLE, "d01": ELIGIBLE}, fail_v=("d01",))
    with pytest.raises(E.ScreenError, match="check .v. failed for d01"):
        evaluate(res, 1)
    stop = SJ.check_v_stop_record([{"name": "d01", "n": 300, "pass": False}])
    with pytest.raises(E.ScreenError, match="not a J5 screen result"):
        evaluate(stop, 1)


# ---------------------------------------------------------------- the walk order

def test_walk_order_is_the_numpy_permutation():
    seed = E.proposed_order_seed(SJ.POOL_SHA256)
    order = E.walk_order(NAMES, seed)
    perm = np.random.default_rng(seed).permutation(24)
    assert order == [NAMES[int(i)] for i in perm]
    assert sorted(order) == sorted(NAMES) and order == E.walk_order(NAMES, seed)
    assert order != E.walk_order(NAMES, seed + 1)
    with pytest.raises(E.ScreenError):
        E.walk_order(NAMES[:23] + ["d00"], 1)


def test_proposed_order_seed():
    assert E.proposed_order_seed("0000000a" + "f" * 56) == 10 and E.proposed_order_seed("ff" * 32) == 2 ** 32 - 1
    assert L.order_seed() == E.proposed_order_seed(SJ.POOL_SHA256)                         # the launcher's own copy


# ---------------------------------------------------------------- selection: 20 tasks over both batches, all primary

def _checked(names, n_eligible, batch, sha):
    """A selection record as the command line makes one: names, template hash and order seed all checked."""
    r = make_result({n: ELIGIBLE for n in names[:n_eligible]}, names=names, pool_sha256=sha)
    return E.evaluate(r, E.proposed_order_seed(sha), batch=batch, pool_sha256=sha, names=names,
                      template_sha256=TEMPLATE)


def _batches(k1, k2):
    return _checked(FIRST, k1, 1, FIRST_SHA256), _checked(NAMES, k2, 2, SJ.POOL_SHA256)


def test_the_counts_are_j5s():
    """J5's plan: 20 tasks, no reserves, this one second batch of 24, no third, and a stop under 10 tasks."""
    assert E.N_PRIMARY == 20 and E.BATCH_SIZES == {1: 48, 2: 24} and E.BATCH_SIZES[2] == SJ.N_CANDIDATES
    assert E.N_MINIMUM == 10
    assert not hasattr(E, "N_RESERVE")
    with pytest.raises(KeyError):
        E.evaluate(make_result(), 9, batch=3, pool_sha256=SJ.POOL_SHA256)


def test_the_first_20_eligible_over_both_walks_are_the_tasks():
    b1, b2 = _batches(11, 24)
    walk = [n for n in E.walk_order(FIRST, E.proposed_order_seed(FIRST_SHA256)) if n in FIRST[:11]] + \
        E.walk_order(NAMES, E.proposed_order_seed(SJ.POOL_SHA256))
    both = E.combine(b1, b2)
    assert both["eligible_walk"] == walk and both["n_eligible"] == 35 and both["primaries"] == walk[:20]
    assert both["n_primary"] == 20 and both["short_by"] == 0
    assert not [k for k in both if "reserve" in k]
    assert all(b2["candidates"][n]["walk_position"] == i for i, n in enumerate(b2["walk_order"]))


@pytest.mark.parametrize("k1,k2,tasks,short", [
    (0, 0, 0, 20), (3, 6, 9, 11), (3, 7, 10, 10), (9, 0, 9, 11), (15, 4, 19, 1), (15, 5, 20, 0), (15, 6, 20, 0),
    (0, 24, 20, 0)])
def test_short_of_20_after_both_batches(k1, k2, tasks, short):
    """There's no third batch: J5 runs with what it has, and stops and asks under 10."""
    both = E.combine(*_batches(k1, k2))
    assert len(both["primaries"]) == tasks and both["short_by"] == short and "second_batch_needed" not in both
    assert both["below_minimum"] is (k1 + k2 < 10)


def test_this_batch_has_its_own_size_and_pool():
    _, b2 = _batches(10, 12)
    assert b2["batch"] == 2 and b2["n_candidates"] == 24 and b2["pool_sha256"] == SJ.POOL_SHA256
    assert b2["walk_order"] == E.walk_order(NAMES, E.proposed_order_seed(SJ.POOL_SHA256))
    assert b2["seeds"] == list(range(1400, 1408)) and b2["n_eligible"] == 12
    assert not {"primaries", "short_by", "second_batch_needed"} & set(b2)      # on its own it selects nothing
    with pytest.raises(E.ScreenError, match="lists 24 candidates"):
        E.evaluate(make_result(), 9, pool_sha256=SJ.POOL_SHA256)
    with pytest.raises(E.ScreenError, match="pool hash"):
        E.evaluate(make_result(), 9, batch=2)                                  # the default is batch 1's pool


@pytest.mark.parametrize("k1,k2,from2,short", [(10, 12, 10, 0), (19, 1, 1, 0), (10, 5, 5, 5), (0, 24, 20, 0),
                                               (0, 0, 0, 20)])
def test_combine_continues_the_walk_into_the_second_batch(k1, k2, from2, short):
    b1, b2 = _batches(k1, k2)
    both = E.combine(b1, b2)
    assert both["primaries"] == b1["eligible_walk"] + b2["eligible_walk"][:from2]
    assert both["n_eligible"] == k1 + k2 and both["short_by"] == short and both["below_minimum"] is (k1 + k2 < 10)
    assert both["pools"] == [FIRST_SHA256, SJ.POOL_SHA256]


def test_combine_refuses_what_j5_does_not_allow():
    b1, b2 = _batches(10, 12)
    with pytest.raises(E.ScreenError, match="no second batch"):
        E.combine(_checked(FIRST, 20, 1, FIRST_SHA256), b2)
    for bad in ((b1, b1), (b2, b1), (b1, {"kind": "j5_screen"}), (E.combine(b1, b2), b2)):
        with pytest.raises(E.ScreenError, match="not batch"):
            E.combine(*bad)
    with pytest.raises(E.ScreenError, match="same pool hash"):
        E.combine(b1, dict(b2, pool_sha256=FIRST_SHA256))
    with pytest.raises(E.ScreenError, match="appear in two batches"):
        E.combine(b1, _checked(FIRST[:1] + NAMES[1:], 3, 2, SJ.POOL_SHA256))
    for key in ("candidates_checked_against_pool_file", "template_checked", "order_seed_is_proposed_rule"):
        with pytest.raises(E.ScreenError, match="batch 2's selection record has %s" % key):
            E.combine(b1, dict(b2, **{key: False}))
        with pytest.raises(E.ScreenError, match="batch 1's selection record has %s" % key):
            E.combine({k: v for k, v in b1.items() if k != key}, b2)


def test_rates_and_counts_are_reported():
    sel = evaluate(make_result({"d03": ELIGIBLE}), 7)
    c = sel["candidates"]["d03"]
    assert (c["n"], c["strict_k"], c["g_k"], c["format_route_k"], c["all_gate_fail_groups"]) == (64, 20, 40, 8, 0)
    assert c["rates"] == {"strict": 0.3125, "g": 0.625, "format_route": 0.125} and c["check_v_n"] == 100
    assert sel["order_seed"] == 7 and sel["order_seed_is_proposed_rule"] is False
    assert sel["n_candidates"] == 24 and sel["seeds"] == list(SJ.SEEDS)


# ---------------------------------------------------------------- refusals

def _broken(fn):
    res = make_result({"d00": ELIGIBLE})
    fn(res)
    return res


@pytest.mark.parametrize("mutate,match", [
    (lambda r: r.update(kind="other"), "not a J5 screen"),
    (lambda r: r.update(pool_sha256="0" * 64), "pool hash"),
    (lambda r: r.update(pool_sha256=E.SJ.POOL_SHA256), "pool hash"),
    (lambda r: r["candidates"].pop(), "23 candidates"),
    (lambda r: r["candidates"].__setitem__(1, "d00"), "unique"),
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
        evaluate(_broken(mutate), 1)


def test_the_fixed_settings_are_this_jobs_too():
    """eligibility.py takes them from batch 1's screen_job.py. They're the values this batch's job records."""
    assert dict(E.FIXED) == {"maxtok": 256, "policy": SJ.POLICY, "policy_revision": SJ.POLICY_REVISION,
                             "sampling": SJ.SAMPLING, "policy_dtype": "float32", "autocast_dtype": "bfloat16"}
    assert (E.SJ.SEEDS, E.SJ.GEN) == (SJ.SEEDS, SJ.GEN) and SJ.MAXTOK == 256
    assert (SJ.POLICY_DTYPE, SJ.AUTOCAST_DTYPE) == ("float32", "bfloat16")


# ---------------------------------------------------------------- the pool file's order and the template hash

def test_candidates_must_be_in_the_pool_files_order():
    """The walk permutes positions, so a reordered candidate list would change the walk. names fixes it."""
    res = make_result({"d00": ELIGIBLE})
    assert evaluate(res, 1, names=NAMES)["candidates_checked_against_pool_file"] is True
    assert evaluate(res, 1)["candidates_checked_against_pool_file"] is False
    swapped = make_result({"d00": ELIGIBLE})
    swapped["candidates"][0], swapped["candidates"][1] = swapped["candidates"][1], swapped["candidates"][0]
    assert evaluate(swapped, 1)["walk_order"] != evaluate(res, 1)["walk_order"]
    with pytest.raises(E.ScreenError, match="CANDIDATES order"):
        evaluate(swapped, 1, names=NAMES)


def test_the_template_hash_is_checked_when_given():
    res = make_result({"d00": ELIGIBLE})
    sel = evaluate(res, 1, template_sha256=TEMPLATE)
    assert sel["template_checked"] is True and sel["template_sha256"] == TEMPLATE
    with pytest.raises(E.ScreenError, match="template_sha256"):
        evaluate(res, 1, template_sha256="8" * 64)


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


def test_pool_names_on_the_test_pool(pool):
    """On the pool under test, the ast reading gives the same names, in the same order, as importing it. It has this
    batch's shape: 8 of each input type, a reference and arguments for each name, and batch 1's stub list."""
    names = E.pool_names(Path(pool.__file__), SJ.POOL_SHA256)
    assert names == [t.name for t in pool.CANDIDATES] and len(names) == 24
    kinds = [pool.INPUT_TYPES[n] for n in names]
    assert sorted(kinds) == ["int"] * 8 + ["list"] * 8 + ["str"] * 8 and set(pool.ARGS) == set(names)
    assert len(pool.STUBS) == 11 and set(pool.REFERENCES) == set(names)


def test_every_reference_is_at_most_255_bytes_fenced(pool):
    """The plan expects check (v) to pass for every candidate, by the first plan's byte bound."""
    size = {t.name: len(("\n" + SJ.fenced(pool.REFERENCES[t.name])).encode("utf-8")) for t in pool.CANDIDATES}
    assert {n: b for n, b in size.items() if b > 255} == {}


# ---------------------------------------------------------------- the command line

def _cli_flags(pool_file, sha, *more):
    return ["--pool-file", str(pool_file), "--pool-sha256", sha, "--template-sha256", TEMPLATE] + list(more)


@pytest.fixture
def first(tmp_path):
    """A made-up first batch with 13 eligible, and its selection record as the command line writes it."""
    f1, sha1 = fake_pool(tmp_path, FIRST)
    s1, sel1 = tmp_path / "s1.json", tmp_path / "sel1.json"
    s1.write_text(json.dumps(make_result({n: ELIGIBLE for n in FIRST[:13]}, names=FIRST, pool_sha256=sha1)),
                  encoding="utf-8")
    assert E.main([str(s1), "--out", str(sel1)] + _cli_flags(f1, sha1)) == 0
    return sel1


def test_cli(tmp_path, capsys, first):
    """--first makes the screen the second batch's and writes the combined record."""
    pool_file, sha = fake_pool(tmp_path, NAMES)
    p, out = tmp_path / "screen.json", tmp_path / "both.json"
    p.write_text(json.dumps(make_result({n: ELIGIBLE for n in NAMES[:9]}, pool_sha256=sha)), encoding="utf-8")
    seed = E.proposed_order_seed(sha)
    capsys.readouterr()
    flags = ["--first", str(first)] + _cli_flags(pool_file, sha)
    assert E.main([str(p), "--out", str(out)] + flags) == 0
    said = capsys.readouterr().out
    assert "eligible 9 of 24 in this batch; J5 has 20 of 20 tasks; second batch needed: no" in said
    both, b1 = (json.loads(x.read_text(encoding="utf-8")) for x in (out, first))
    assert both["kind"] == "j5_selection_combined" and both["short_by"] == 0 and both["n_eligible"] == 22
    assert both["primaries"] == b1["eligible_walk"] + both["second"]["eligible_walk"][:7]
    assert both["first_selection_sha256"] == hashlib.sha256(first.read_bytes()).hexdigest()
    assert both["second"]["screen_sha256"] == hashlib.sha256(p.read_bytes()).hexdigest()
    assert both["second"]["order_seed"] == seed and both["second"]["order_seed_is_proposed_rule"] is True
    assert both["second"]["candidates_checked_against_pool_file"] is both["second"]["template_checked"] is True
    assert both["second"]["walk_checked_against_plan"] is False                # so the launcher checks it: --walk
    assert both["batches"][1] == L.RUN_ID
    assert E.main([str(p), "--order-seed", str(seed)] + flags) == 0
    assert E.main([str(p), "--order-seed", str(seed + 1)] + flags) == 1
    assert "but the pool hash gives %d" % seed in capsys.readouterr().err
    assert E.main([str(p)] + _cli_flags(pool_file, sha)) == 1                  # without --first, 24 isn't a batch
    assert "lists 24 candidates" in capsys.readouterr().err
    bad = tmp_path / "bad.json"
    bad.write_text(json.dumps(_broken(lambda r: (r.update(pool_sha256=sha), r["groups"].pop()))), encoding="utf-8")
    assert E.main([str(bad)] + flags) == 1
    assert "7 of 8 groups" in capsys.readouterr().err


def test_cli_refuses_a_wrong_order_template_or_pool_file(tmp_path, capsys, first):
    pool_file, sha = fake_pool(tmp_path, NAMES)
    p, more = tmp_path / "screen.json", ["--first", str(first)]
    p.write_text(json.dumps(make_result({}, names=NAMES[::-1], pool_sha256=sha)), encoding="utf-8")
    assert E.main([str(p)] + more + _cli_flags(pool_file, sha)) == 1
    assert "CANDIDATES order" in capsys.readouterr().err
    p.write_text(json.dumps(make_result({}, pool_sha256=sha)), encoding="utf-8")
    assert E.main([str(p)] + more + _cli_flags(pool_file, sha)[:-1] + ["8" * 64]) == 1
    assert "template_sha256" in capsys.readouterr().err
    assert E.main([str(p)] + more + _cli_flags(tmp_path / "none.py", sha)) == 1
    assert "can't read the pool file" in capsys.readouterr().err
    other, _ = fake_pool(tmp_path, NAMES[::-1])
    assert E.main([str(p)] + more + _cli_flags(other, sha)) == 1
    assert "pool file's SHA-256" in capsys.readouterr().err
    with pytest.raises(SystemExit):                                           # --template-sha256 is required
        E.main([str(p), "--pool-file", str(pool_file), "--pool-sha256", sha])


def test_cli_on_the_test_pool(tmp_path, pool, capsys, first):
    """With the pool under test, the walk the script uses is the one the launcher checks the plan's table with."""
    names = [t.name for t in pool.CANDIDATES]
    p, out = tmp_path / "screen.json", tmp_path / "both.json"
    p.write_text(json.dumps(make_result({names[0]: ELIGIBLE}, names=names)), encoding="utf-8")
    pool_file = tmp_path / "pool_under_test.py"
    pool_file.write_bytes(TEST_POOL)
    capsys.readouterr()
    assert E.main([str(p), "--first", str(first), "--out", str(out)] + _cli_flags(pool_file, SJ.POOL_SHA256)) == 0
    sel = json.loads(out.read_text(encoding="utf-8"))["second"]
    assert sel["order_seed_is_proposed_rule"] is True and sel["eligible_walk"] == [names[0]]
    assert "J5 has 14 of 20 tasks" in capsys.readouterr().out
    assert sel["walk_order"] == E.walk_order(names, L.order_seed())


@pytest.mark.parametrize("data,words", [
    (b"", "doesn't read as JSON"), (b'{"kind": "j5_screen", "gro', "doesn't read as JSON"),
    (b"\xff\xfe{}", "doesn't read as JSON"), (b"[]", "isn't a JSON object"), (b"null", "isn't a JSON object"),
    (None, "doesn't read as JSON"), ("groups", "doesn't have the shape"), ("check_v", "doesn't have the shape")])
def test_cli_refuses_an_unreadable_file(tmp_path, capsys, data, words, first):
    """A cut or wrong file is a refusal with a reason and exit 1, for the screen file and for --first."""
    pool_file, sha = fake_pool(tmp_path, NAMES)
    good, bad, out = tmp_path / "good.json", tmp_path / "bad.json", tmp_path / "both.json"
    res = make_result({}, pool_sha256=sha)
    good.write_text(json.dumps(res), encoding="utf-8")
    if isinstance(data, str):
        bad.write_text(json.dumps(dict(res, **{data: [1]})), encoding="utf-8")
    elif data is not None:
        bad.write_bytes(data)
    assert E.main([str(bad), "--first", str(first), "--out", str(out)] + _cli_flags(pool_file, sha)) == 1
    err = capsys.readouterr().err
    assert err.startswith("REFUSED: ") and words in err and not out.exists()
    if not isinstance(data, str):
        assert E.main([str(good), "--first", str(bad), "--out", str(out)] + _cli_flags(pool_file, sha)) == 1
        err = capsys.readouterr().err
        assert "the first batch's selection record" in err and words in err and not out.exists()


# ---------------------------------------------------------------- one pool pin, everywhere

PLANS = [p for p in (LANE / "PRESPEC.md", LANE / "PRESPEC_DRAFT.md") if p.is_file()]
TEXTS = sorted(p for p in LANE.rglob("*") if p.is_file() and p.suffix in (".py", ".md", ".json"))
BLANK = "filled at freeze"


def pin_problems(texts, pinned):
    """Every line of texts ({name: text}) that gives another hash for this batch's pool, or another order seed.
    pinned is None while the pin is unset: then no line may give either. A 2.10 row for a test file isn't a pin."""
    seeds, out = {str(E.proposed_order_seed(pinned))} if pinned else set(), []
    for name, text in texts.items():
        for i, line in enumerate(text.split("\n"), 1):
            low, where = line.lower(), "%s:%d" % (name, i)
            if re.fullmatch(r"\| tests/\w+\.py \| [0-9a-f]{64} \|", line):
                continue
            if "pool" in low and set(re.findall(r"\b[0-9a-f]{64}\b", low)) - {pinned}:
                out.append(where + " gives another pool hash")
            if re.search(r"order.?seed", low) and set(re.findall(r"\b\d{7,}\b", low)) - seeds:
                out.append(where + " gives another order seed")
    return out


@pytest.mark.parametrize("plan", PLANS, ids=lambda p: p.name)
def test_the_pool_pin_and_its_order_seed_agree_everywhere(plan):
    """The job, the plan and every other file here name one pool, or none while the pin is unset. Only the job and
    the plan hold its hash or its seed; everything else works them out."""
    text = plan.read_text(encoding="ascii")
    (pin_cell,) = re.findall(r"(?m)^\| the pool's LF SHA-256 \| (.+) \|$", text)
    (seed_cell,) = re.findall(r"(?m)^\| ORDER_SEED \| (.+) \|$", text)
    if plan.name == "PRESPEC.md":
        assert PINNED and pin_cell == SJ.POOL_SHA256 and seed_cell == str(E.proposed_order_seed(SJ.POOL_SHA256))
    else:
        assert (pin_cell, seed_cell) in ((BLANK, BLANK), (SJ.POOL_SHA256, str(L.order_seed())))
    files = {p.relative_to(LANE).as_posix(): p.read_text(encoding="utf-8") for p in TEXTS}
    assert pin_problems(files, SJ.POOL_SHA256 if PINNED else None) == []
    marks = (SJ.POOL_SHA256[:8], str(L.order_seed()))
    holders = {name for name, text in files.items() if any(m in text for m in marks)}
    assert holders - {"selection_combined.json"} <= {"screen_job.py", plan.name} and bool(holders) is PINNED


@pytest.mark.parametrize("plan", PLANS, ids=lambda p: p.name)
def test_every_freeze_cell_has_room_for_its_value(plan):
    """The freeze fills the tables of 2.6, 2.10 and 2.11 with real values. Each row must still fit 118 characters."""
    text = plan.read_text(encoding="ascii")

    def fill(m):
        label = m.group(1)
        full = "a" * 64 if "SHA-256" in label or label.endswith(".py") else "b" * 40
        return "| %s | %s |" % (label, full)
    text, n = re.subn(r"(?m)^\| ([^|]+) \| filled at freeze \|$", fill, text)
    code = len([p for p in LANE.rglob("*.py") if "__pycache__" not in p.parts])
    assert n == (0 if plan.name == "PRESPEC.md" else 3 + code + 9)
    left = [ln for ln in text.split("\n") if "| filled at freeze |" in ln]
    text = text.replace("| filled at freeze |", '| 2026-12-22 "%s" |' % ("w" * 29))              # section 7's words
    assert len(left) == (0 if plan.name == "PRESPEC.md" else 1) and all(ln.startswith("| screen_b2 |") for ln in left)
    assert [ln for ln in text.split("\n") if len(ln) > 118] == []


@pytest.mark.parametrize("plan", PLANS, ids=lambda p: p.name)
def test_the_plans_walk_is_the_pinned_pools(plan, pool):
    """Section 2.6's table is the walk over the pinned pool. Before the freeze the block only says what goes there."""
    text = plan.read_text(encoding="ascii")
    names = E.pool_names(Path(pool.__file__), SJ.POOL_SHA256)
    if plan.name == "PRESPEC.md" or E.plan_walk(text):
        assert PINNED and E.plan_walk(text) == E.walk_order(names, E.proposed_order_seed(SJ.POOL_SHA256))
    else:
        (block,) = re.findall(r"(?ms)^```walk\n(.*?)^```$", text)
        assert block == "filled at freeze, from: launch_j5_screen.py --walk\n"


def flat(plan):
    return re.sub(r"\s+", " ", plan.read_text(encoding="ascii"))


@pytest.mark.parametrize("plan", PLANS, ids=lambda p: p.name)
def test_the_plan_keeps_the_steps_and_records_of_the_first_one(plan):
    """What has to happen before the launch, and what 2.11 has to show for it. The launcher checks few of these
    itself, so a plan that drops one loses it."""
    text, one = plan.read_text(encoding="ascii"), flat(plan)
    part = text[text.index("The order of events."):text.index("## 2. ")]
    steps = re.findall(r"(?m)^(\d)\. (.*(?:\n   .*)*)", part)
    want = ("FR checks all 30 tasks", "on the author's words for it", "This build passed its review",
            "The author's yes for the launch is in section 7", "frozen with the author's words",
            "reads OSF's public record",
            "launch_j5_screen.py --walk passes on it", "committed and timestamped")
    assert [n for n, _ in steps] == [str(i + 1) for i in range(len(want))]
    for (n, step), words in zip(steps, want):
        assert words in re.sub(r"\s+", " ", step), n
    assert "If it isn't, FR asks the author and launches nothing. The launcher doesn't check this." in one
    fields = re.findall(r"(?m)^\| ([^|]+) \| [^|]+ \|$", text[text.index("### 2.11 "):text.index("## 5. ")])
    for field in ("FR's newness and shape verdict on the 30 tasks, with its date",
                  "FR's newness and shape verdict on the pinned file, with its date",
                  "the author's words for committing and timestamping the pool",
                  "the seed scan of 1400-1699, repeated, with its date"):
        assert fields.count(field) == 1, field


@pytest.mark.parametrize("plan", PLANS, ids=lambda p: p.name)
def test_the_plan_says_which_record_selects_and_what_voids_one(plan):
    one = flat(plan)
    for words in ("If this batch runs, the selection is the combined record over both.",
                  "If this batch's screen gives no result that eligibility.py accepts and no second attempt is "
                  "approved, the first batch's committed record is the selection",
                  "A second attempt is possible only if eligibility.py accepts no result from this one.",
                  "before anyone works out a pass rate from a result that was refused",
                  "If check (v) stops the screen, there's no second attempt",
                  "**A combined record counts only if** its second.walk_order is this table and its "
                  "first_selection_sha256 is 2.11's hash",
                  "What refuses a wrong walk. For the first pool eligibility.py selects nothing",
                  "**The verdict that counts** is the one on the pinned file, 24 of 24",
                  "Newness covers the first batch's 48 tasks too",
                  "two empty templates, one of them with the first pool's stub list",
                  "it hasn't seen E1b's or J2's per-task results, or the first batch's rates"):
        assert words in one, words


@pytest.mark.parametrize("plan", PLANS, ids=lambda p: p.name)
def test_section_7s_hours_add_up(plan):
    """The expected and the slow hours, from the parts the plan gives, at the launcher's all-in price."""
    one = flat(plan)

    def hours(pattern):
        return float(re.search(pattern.replace("#", r"([\d.]+)"), one)[1])

    def usd(h):
        return -(-h * L.ALL_IN_USD_H * 100 // 1) / 100
    up, work = hours("Its instance was up # h"), hours("Sampling and scoring took # h of that")
    rest = hours("The other # h is the boot, the installs, the download and the loading")
    slow = hours("sampling and scoring take # h, so the run takes 0.817 h, USD 1.54")
    assert "that comes to 0.731 h, USD 1.38. The table keeps 0.743 h and USD 1.40, the estimate" in one
    assert round(up - work, 4) == rest and work / 2 < slow < work
    assert round(rest + work / 2, 3) == 0.731 and round(rest + slow, 3) == 0.817
    assert (usd(rest + work / 2), usd(rest + slow)) == (1.38, 1.54)
    assert "prints USD %.2f for that case" % L.SLOW_USD in one and usd(L.EXPECTED_H) == L.EXPECTED_USD


def test_pin_problems_finds_a_wrong_value():
    new, other = "0000000b" + "1" * 56, "3" * 64
    good = {"a": "POOL = %s\nORDER_SEED = 11\nthe selection's %s" % (new, other)}
    assert pin_problems(good, new) == []
    assert len(pin_problems(good, None)) == 1
    row = "| tests/standin_pool.py | %s |" % other                                # 2.10's row, by its exact form
    assert pin_problems({"a": row}, new) == [] and len(pin_problems({"a": row.replace("tests/", "")}, new)) == 1
    for line in ("POOL_SHA256 = %s" % other, "the pool is %s" % other, "--order-seed %d" % (10 ** 9)):
        assert len(pin_problems({"a": line}, new)) == 1, line
