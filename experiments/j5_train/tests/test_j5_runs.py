"""j5_runs.py's tests, and the public-file rules for build:job's files. No model, no network, no AWS, no git process.
Nothing under runs/ is read or written: j5_runs only names its folders.

An audit hook fails any test here that starts a process or opens a socket, so a real AWS CLI can't be reached.

DELEGATED 2026-12-22: chosen by the assistant on the author's instruction; the author hasn't read the final text and
can veto it. That covers the cases below.
"""
from __future__ import annotations

import copy
import hashlib
import importlib.util
import json
import re
import socket
import subprocess
import sys

import pytest

import j5_runs as R
from conftest import LANE, ROOT

POOL_SHA, POOL_B2_SHA = "ab" * 32, "cd" * 32
NAMES = ["task_%02d" % i for i in range(48)]


class Blocked(Exception):
    pass


GUARD = {"on": False}
STOPPED = ("subprocess.Popen", "os.system", "os.startfile", "os.exec", "os.spawn", "os.posix_spawn", "socket.connect",
           "socket.getaddrinfo", "socket.bind")


def _hook(event, args):
    if GUARD["on"] and event in STOPPED:
        raise Blocked(event)


sys.addaudithook(_hook)


@pytest.fixture(autouse=True)
def _no_process():
    GUARD["on"] = True
    yield
    GUARD["on"] = False


def test_the_hook_stops_a_real_aws_call():
    with pytest.raises(Blocked):
        subprocess.run(["aws", "sts", "get-caller-identity"], capture_output=True)
    with pytest.raises(Blocked):
        socket.getaddrinfo("localhost", 443)


# ------------------------------------------------------------------------------------------
# made-up inputs
def selection_record(n_eligible=22, **over):
    """A record in eligibility.py's shape. Every second name of a walk that isn't in name order is ineligible until
    n_eligible are left."""
    walk = NAMES[::-1]
    flags = dict.fromkeys(walk, True)
    for n in walk[1::2] + walk[::2]:
        if sum(flags.values()) == n_eligible:
            break
        flags[n] = False
    eligible = [n for n in walk if flags[n]]
    out = {"kind": "j5_selection", "batch": 1, "pool_sha256": POOL_SHA, "walk_order": walk, "eligible_walk": eligible,
           "primaries": eligible[:20], "candidates": {n: {"eligible": flags[n]} for n in NAMES},
           "candidates_checked_against_pool_file": True, "template_checked": True,
           "order_seed_is_proposed_rule": True, "short_by": max(0, 20 - n_eligible),
           "second_batch_needed": n_eligible < 20}
    out.update(over)
    return out


def as_bytes(obj):
    return (json.dumps(obj, indent=1, sort_keys=True) + "\n").encode("ascii")


def read_sel(record, **kw):
    data = as_bytes(record)
    return R.read_selection(data, kw.get("sha256", R.lf_sha256(data)), kw.get("pool", POOL_SHA))


def screens_code():
    """The screen's own eligibility.py, whose combine() and main() write the record that joins two batches."""
    folder = ROOT / "experiments" / "j5_screen"
    sys.path.insert(0, str(folder))
    try:
        spec = importlib.util.spec_from_file_location("j5_eligibility_for_test", folder / "eligibility.py")
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod
    finally:
        sys.path.remove(str(folder))


def joined(first, n2=9, pool_b2=POOL_B2_SHA, n=24):
    """-> (the first batch's own record as bytes, the record that joins it with a second one that has n2 eligible of
    n), as the command line in eligibility.py writes them: combine()'s record plus its two keys."""
    walk = ["more_%02d" % i for i in range(n)]
    second = {k: v for k, v in first.items() if k not in ("primaries", "short_by", "second_batch_needed")}
    second.update(batch=2, pool_sha256=pool_b2, walk_order=walk, eligible_walk=walk[n - n2:], n_eligible=n2,
                  candidates={w: {"eligible": i >= n - n2} for i, w in enumerate(walk)})
    data = as_bytes(first)
    return data, dict(screens_code().combine(first, second), second=second,
                      first_selection_sha256=hashlib.sha256(data).hexdigest())


def read_joined(record, first, **kw):
    data = as_bytes(record)
    second = {"pool_sha256": POOL_B2_SHA, "first": first, "first_sha256": R.lf_sha256(first)}
    return R.read_selection(data, R.lf_sha256(data), kw.pop("pool", POOL_SHA), dict(second, **kw))


def layout_rows(n):
    """A layout that keeps every rule, made here so that these tests don't need RHOB's file."""
    rows = []
    for inst in range(n):
        for k in range(4):
            task = (inst + 3 * k) % n
            arms = R.CONDITIONS if (inst + k) % 2 else R.CONDITIONS[::-1]
            rows += [{"instance": inst, "position": 2 * k + j, "task_order": task, "pair": k,
                      "seed": 1600 + 4 * task + k, "condition": arm} for j, arm in enumerate(arms)]
    return rows


def layout_bytes(rows):
    return "".join(json.dumps(r) + "\n" for r in rows).encode("ascii")


def read_lay(rows, n):
    data = layout_bytes(rows)
    return R.read_layout(data, R.lf_sha256(data), n)


# ------------------------------------------------------------------------------------------
# the names the other builders use
def test_the_constants():
    assert R.STAGES == ("trial", "main", "relaunch") and R.CONDITIONS == ("judge", "judgegate")
    assert R.TRIAL_SEEDS == (1690, 1691) and R.RUNS_PER_INSTANCE == {"trial": 4, "main": 8, "relaunch": 1}
    assert R.MAX_RELAUNCHES == 16 and R.S3_ROOT == "e1/j5"
    assert R.ROW_KEYS == ("stage", "instance", "position", "task_order", "pair", "seed", "condition", "task",
                          "run_id", "relaunch_of")
    assert R.RUNS_DIR == ROOT / "runs" / "j5"
    assert R.STATE_DIR == R.RUNS_DIR / "train_state" and R.PINNED_DIR == R.RUNS_DIR / "pinned"


def test_lf_sha256_reads_crlf_as_lf():
    assert R.lf_sha256(b"a\r\nb\n") == R.lf_sha256(b"a\nb\n") != R.lf_sha256(b"a\rb\n")
    assert R.lf_sha256(b"") == "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"


# ------------------------------------------------------------------------------------------
# the selection record
def test_a_good_selection():
    sel = read_sel(selection_record(22))
    assert set(sel) == {"walk_order", "eligible_walk", "primaries", "second_batch_needed", "pool_of"}
    assert sel["pool_of"] == dict.fromkeys(NAMES, POOL_SHA)
    assert len(sel["eligible_walk"]) == 22 and sel["primaries"] == sel["eligible_walk"][:20]
    assert len(read_sel(selection_record(10))["primaries"]) == 10
    assert [read_sel(selection_record(n))["second_batch_needed"] for n in (10, 19, 20, 22)] == [
        True, True, False, False]
    data = as_bytes(selection_record(22))
    crlf = data.replace(b"\n", b"\r\n")
    assert R.read_selection(crlf, R.lf_sha256(data), POOL_SHA) == sel


def _swap(rec, key):
    rec[key] = [rec[key][1], rec[key][0]] + rec[key][2:]


BAD_SELECTIONS = {
    "combined": (lambda r: r.update(kind="j5_selection_combined"), "joins two screen batches, and the second one's"),
    "kind": (lambda r: r.update(kind="j5_screen"), "first batch"),
    "batch 2": (lambda r: r.update(batch=2), "first batch"),
    "batch true": (lambda r: r.update(batch=True), "first batch"),
    "pool unchecked": (lambda r: r.update(candidates_checked_against_pool_file=False), "candidates_checked"),
    "template unchecked": (lambda r: r.update(template_checked=1), "template_checked"),
    "seed rule": (lambda r: r.pop("order_seed_is_proposed_rule"), "order_seed"),
    "another pool": (lambda r: r.update(pool_sha256="cd" * 32), "for pool"),
    "walk repeats": (lambda r: r["walk_order"].append(r["walk_order"][0]), "each candidate once"),
    "walk short": (lambda r: r["walk_order"].pop(), "each candidate once"),
    "flag missing": (lambda r: r["candidates"]["task_03"].pop("eligible"), "eligible flag"),
    "flag a number": (lambda r: r["candidates"]["task_03"].update(eligible=1), "eligible flag"),
    "eligible out of order": (lambda r: _swap(r, "eligible_walk"), "eligible candidates in order"),
    "an eligible one left out": (lambda r: r["eligible_walk"].pop(3), "eligible candidates in order"),
    "primaries out of order": (lambda r: _swap(r, "primaries"), "primaries"),
    "primaries short": (lambda r: r["primaries"].pop(), "primaries"),
    "no walk": (lambda r: r.update(walk_order=None), "lacks its walk"),
    "short, it says": (lambda r: r.update(second_batch_needed=True), "short_by and second_batch_needed"),
    "a number for a flag": (lambda r: r.update(second_batch_needed=0), "short_by and second_batch_needed"),
    "no word on it": (lambda r: r.pop("second_batch_needed"), "short_by and second_batch_needed"),
    "another gap": (lambda r: r.update(short_by=1), "short_by and second_batch_needed"),
    "a name for a shell": (lambda r: r["walk_order"].__setitem__(0, "x; rm"), "plain lowercase name"),
}


@pytest.mark.parametrize("case", BAD_SELECTIONS)
def test_bad_selections_are_refused(case):
    change, why = BAD_SELECTIONS[case]
    rec = selection_record(22)
    change(rec)
    with pytest.raises(R.BadRuns, match=why):
        read_sel(rec)


@pytest.mark.parametrize("n1,n2", ((12, 9), (12, 8), (12, 24), (12, 3), (19, 1), (4, 6), (12, 0)))
def test_a_record_that_joins_two_batches(n1, n2):
    first, record = joined(selection_record(n1), n2)
    sel, one = read_joined(record, first), selection_record(n1)
    two = record["second"]
    assert sel["walk_order"] == one["walk_order"] + two["walk_order"]
    assert sel["eligible_walk"] == one["eligible_walk"] + two["eligible_walk"] == record["eligible_walk"]
    assert sel["primaries"] == sel["eligible_walk"][:20] and len(sel["primaries"]) == min(20, n1 + n2)
    assert sel["second_batch_needed"] is False, "J5's plan runs with the number the two batches give"
    assert sel["pool_of"] == {**dict.fromkeys(NAMES, POOL_SHA), **dict.fromkeys(two["walk_order"], POOL_B2_SHA)}
    left = [t for t in sel["eligible_walk"][20:]] + [t for t in sel["walk_order"] if t not in sel["eligible_walk"]]
    assert R.trial_tasks(sel) == left[:2] and not set(left[:2]) & set(sel["primaries"])
    if n1 + n2 >= 22:
        assert set(R.trial_tasks(sel)) <= set(two["eligible_walk"]), "the next eligible ones come first"
    else:                                               # then the first ineligible ones, from the first batch's walk
        assert R.trial_tasks(sel)[-1] in one["walk_order"]


def test_the_committed_record_and_a_second_batch():
    """The first batch's real record has 12 tasks, so there the trial's are its first two ineligible candidates."""
    data = (ROOT / "experiments" / "j5_selection" / "selection.json").read_bytes()
    one = json.loads(data)
    sel = R.read_selection(data, R.lf_sha256(data), one["pool_sha256"])
    assert (len(sel["primaries"]), sel["second_batch_needed"]) == (12, True)
    assert R.trial_tasks(sel) == ["triangle_number_rank", "last_longest_word"]
    walk = ["more_%02d" % i for i in range(24)]
    second = {k: one[k] for k in ("kind", "candidates_checked_against_pool_file", "template_checked",
                                  "order_seed_is_proposed_rule")}
    second.update(batch=2, pool_sha256=POOL_B2_SHA, walk_order=walk, eligible_walk=walk[:8],
                  candidates={w: {"eligible": i < 8} for i, w in enumerate(walk)})
    record = dict(screens_code().combine(one, second), second=second, first_selection_sha256=R.lf_sha256(data))
    got = read_joined(record, data, pool=one["pool_sha256"])
    assert got["primaries"] == one["eligible_walk"] + walk[:8] and R.trial_tasks(got) == R.trial_tasks(sel)


def _second(**over):
    return lambda r: r["second"].update(over)


BAD_JOINS = {
    "no second record": (lambda r: r.pop("second"), "second batch"),
    "the first batch twice": (_second(batch=1), "second batch"),
    "the second pool unchecked": (_second(candidates_checked_against_pool_file=False), "candidates_checked"),
    "another second pool": (_second(pool_sha256="ef" * 32), "for pool"),
    "the second walk short": (lambda r: r["second"]["walk_order"].pop(), "each candidate once"),
    "a second flag flipped": (lambda r: r["second"]["candidates"]["more_00"].update(eligible=True),
                              "eligible candidates in order"),
    "another first record": (lambda r: r.update(first_selection_sha256="0" * 64), "another first batch's record"),
    "no first record": (lambda r: r.pop("first_selection_sha256"), "another first batch's record"),
    "the pools turned round": (lambda r: r["pools"].reverse(), "two pinned pools"),
    "one pool": (lambda r: r["pools"].pop(), "two pinned pools"),
    "the second batch first": (lambda r: r["eligible_walk"].reverse(), "then the second's"),
    "a task left out": (lambda r: r["eligible_walk"].pop(0), "then the second's"),
    "primaries out of order": (lambda r: _swap(r, "primaries"), "primaries"),
    "primaries short": (lambda r: r["primaries"].pop(), "primaries"),
    "another gap": (lambda r: r.update(short_by=1), "short_by"),
    "a name for a shell": (lambda r: r["second"]["walk_order"].__setitem__(0, "x; rm"), "plain lowercase name"),
}


@pytest.mark.parametrize("case", BAD_JOINS)
def test_bad_joins_are_refused(case):
    change, why = BAD_JOINS[case]
    first, record = joined(selection_record(12))
    change(record)
    with pytest.raises(R.BadRuns, match=why):
        read_joined(record, first)


def test_a_join_and_its_pins():
    first, record = joined(selection_record(12))
    for kw in ({"pool_sha256": ""}, {"first_sha256": ""}, {"pool": ""}):
        with pytest.raises(R.BadRuns, match="the pin is empty"):
            read_joined(record, first, **kw)
    with pytest.raises(R.BadRuns, match="first batch's own record has LF SHA-256"):
        read_joined(record, first, first_sha256="0" * 64)
    with pytest.raises(R.BadRuns, match="one screen batch"):              # the pins say two batches, the record one
        read_joined(selection_record(12), first)
    with pytest.raises(R.BadRuns, match="two pinned pools"):
        read_joined(dict(record, pools=[POOL_SHA] * 2, second=dict(record["second"], pool_sha256=POOL_SHA)), first,
                    pool_sha256=POOL_SHA)
    first, record = joined(selection_record(4), 5)
    with pytest.raises(R.BadRuns, match="9 primaries, not 10 to 20"):
        read_joined(record, first)
    # The screen's code never joins these two, so the records are changed by hand.
    one, two = selection_record(12), joined(selection_record(12))[1]["second"]
    full = as_bytes(selection_record(20))
    record = dict(joined(one)[1], eligible_walk=selection_record(20)["eligible_walk"] + two["eligible_walk"],
                  primaries=selection_record(20)["primaries"], short_by=0, first_selection_sha256=R.lf_sha256(full))
    with pytest.raises(R.BadRuns, match="no second batch"):
        read_joined(record, full)
    again = dict(two, walk_order=NAMES[:1] + two["walk_order"][1:], candidates={
        NAMES[0] if w == "more_00" else w: c for w, c in two["candidates"].items()})
    with pytest.raises(R.BadRuns, match="in both batches"):
        read_joined(dict(joined(one)[1], second=again), as_bytes(one))


def test_a_short_record_that_hides_it_is_refused():
    for n in (10, 19):
        for over in ({"second_batch_needed": False}, {"short_by": 0}):
            with pytest.raises(R.BadRuns, match="don't fit %d primaries" % n):
                read_sel(selection_record(n, **over))


def test_selection_pins():
    rec = selection_record(22)
    for kw in ({"sha256": ""}, {"pool": ""}):
        with pytest.raises(R.BadRuns, match="the pin is empty"):
            read_sel(rec, **kw)
    with pytest.raises(R.BadRuns, match="not the pinned"):
        read_sel(rec, sha256="0" * 64)
    with pytest.raises(R.BadRuns, match="9 primaries"):
        read_sel(selection_record(9))
    for data in (b"{", b"[]", b"\xff", b'{"kind": "j5_selection", "kind": "j5_selection"}'):
        with pytest.raises(R.BadRuns):
            R.read_selection(data, R.lf_sha256(data), POOL_SHA)


# ------------------------------------------------------------------------------------------
# the layout
@pytest.mark.parametrize("n", (10, 13, 19, 20))
def test_a_good_layout(n):
    assert read_lay(layout_rows(n), n) == layout_rows(n)


def _set(i, **kw):
    return lambda rows: rows[i].update(kw)


def _exchange(i, j):
    """Rows i and j trade what they run and keep their places."""
    def change(rows):
        for k in ("task_order", "pair", "seed", "condition"):
            rows[i][k], rows[j][k] = rows[j][k], rows[i][k]
    return change


BAD_LAYOUTS = {
    "a row short": (lambda r: r.pop(), "159 rows"),
    "a key more": (_set(5, task="x"), "keys"),
    "a key less": (lambda r: r[5].pop("pair"), "keys"),
    "a true for a number": (_set(8, pair=True), "wrong kind"),
    "a word for a number": (_set(8, seed="1600"), "wrong kind"),
    "another arm": (_set(8, condition="judge_gate"), "wrong kind"),
    "rows out of order": (lambda r: r.reverse(), "is instance"),
    "a position twice": (_set(1, position=0), "is instance"),
    "a task past the end": (_set(0, task_order=20), "names task"),
    "a pair past the end": (_set(0, pair=4), "names task"),
    "another seed": (_set(0, seed=1700), "seed 1700"),
    "a run twice": (_set(1, condition="judgegate"), "repeats"),
    "pairs pulled apart": (_exchange(1, 2), "aren't one pair"),
}


@pytest.mark.parametrize("case", BAD_LAYOUTS)
def test_bad_layouts_are_refused(case):
    change, why = BAD_LAYOUTS[case]
    rows = layout_rows(20)
    change(rows)
    with pytest.raises(R.BadRuns, match=why):
        read_lay(rows, 20)


def test_layout_pins_and_sizes():
    data = layout_bytes(layout_rows(20))
    with pytest.raises(R.BadRuns, match="the pin is empty"):
        R.read_layout(data, "", 20)
    with pytest.raises(R.BadRuns, match="not the pinned"):
        R.read_layout(data, "0" * 64, 20)
    with pytest.raises(R.BadRuns, match="160 rows, not 152"):
        R.read_layout(data, R.lf_sha256(data), 19)
    for n in (9, 21, True, None):
        with pytest.raises(R.BadRuns, match="not 10 to 20"):
            R.read_layout(data, R.lf_sha256(data), n)
    with pytest.raises(R.BadRuns, match="row 160 isn't valid JSON"):
        R.read_layout(data[:-5], R.lf_sha256(data[:-5]), 20)


def test_rhobs_layout_passes(rhob_dir):
    data = (rhob_dir / "layout.jsonl").read_bytes()
    rows = R.read_layout(data, R.lf_sha256(data), 20)
    assert len(rows) == 160 and {r["seed"] for r in rows} == set(range(1600, 1680))
    spec = importlib.util.spec_from_file_location("rhob_layout_for_test", rhob_dir / "j5_layout.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    assert mod.layout(20) == rows
    for n in range(10, 20):                              # what RHOB would print if fewer than 20 tasks pass
        assert read_lay(mod.layout(n), n) == mod.layout(n)


# ------------------------------------------------------------------------------------------
# rows
def test_run_ids():
    assert R.run_id("trial", "judgegate", "a_b2", 1690) == "j5trial_judgegate_a_b2_s1690"
    assert R.run_id("main", "judge", "a_b2", 1600) == "j5_judge_a_b2_s1600"
    for bad in (("relaunch", "judge", "a", 1600), ("main", "twin", "a", 1600), ("main", "judge", "A", 1600),
                ("main", "judge", "a-b", 1600), ("main", "judge", "a", "1600"), ("main", "judge", "a", -1),
                ("main", "judge", "a\n", 1600), ("main", "judge", "a", True)):
        with pytest.raises(R.BadRuns):
            R.run_id(*bad)


@pytest.mark.parametrize("n", (22, 21, 20, 19, 18, 12))
def test_the_trials_tasks_and_rows(n):
    sel = read_sel(selection_record(n))
    out = [x for x in sel["walk_order"] if x not in sel["eligible_walk"]]
    if n == 22:
        a, b = sel["eligible_walk"][20:22]
    elif n == 21:
        a, b = sel["eligible_walk"][20], out[0]
    else:
        a, b = out[:2]
    assert R.trial_tasks(sel) == [a, b] and not {a, b} & set(sel["primaries"])
    rows = R.trial_rows(sel)
    assert [(r["position"], r["task"], r["condition"], r["seed"]) for r in rows] == [
        (0, a, "judge", 1690), (1, a, "judgegate", 1690), (2, b, "judgegate", 1691), (3, b, "judge", 1691)]
    for r in rows:
        assert tuple(r) == R.ROW_KEYS and r["stage"] == "trial" and r["relaunch_of"] is None
        assert (r["instance"], r["pair"], r["task_order"]) == (0, 0, None)
        R.check_row(r)
    assert len({r["run_id"] for r in rows}) == 4 and R.by_instance(rows[::-1]) == [rows]


def test_no_tasks_left_for_the_trial():
    sel = read_sel(selection_record(20))
    sel = dict(sel, walk_order=sel["primaries"] + ["one_more"])
    with pytest.raises(R.BadRuns, match="only 1 candidates"):
        R.trial_tasks(sel)


@pytest.mark.parametrize("n", (20, 19, 18, 12))
def test_main_rows_and_relaunches(n):
    sel, layout = read_sel(selection_record(n)), read_lay(layout_rows(n), n)
    rows = R.main_rows(sel, layout)
    assert len(rows) == 8 * n
    for r, lay in zip(rows, layout):
        assert tuple(r) == R.ROW_KEYS and r["stage"] == "main" and r["relaunch_of"] is None
        assert {k: r[k] for k in R.LAYOUT_KEYS} == lay and r["task"] == sel["primaries"][lay["task_order"]]
        R.check_row(r)
    groups = R.by_instance(rows[::-1])
    assert [g[0]["instance"] for g in groups] == list(range(n)) and sum(groups, []) == rows
    again = [R.relaunch_row(r) for r in rows]
    for r, a in zip(rows, again):
        assert tuple(a) == R.ROW_KEYS and a["run_id"] == r["run_id"] + "_r1" and a["relaunch_of"] == r["run_id"]
        assert a["stage"] == "relaunch"
        assert all(a[k] == r[k] for k in R.ROW_KEYS if k not in ("stage", "run_id", "relaunch_of"))
        R.check_row(a)
    assert R.by_instance(again[7:3:-1]) == [[a] for a in again[7:3:-1]]    # an instance each, in the order given
    trial = R.trial_rows(sel)
    ids = [r["run_id"] for r in rows + again + trial]
    assert len(set(ids)) == len(ids) == 16 * n + 4
    keys = [R.s3_key(r["stage"], r["run_id"]) for r in rows + again + trial]
    assert len(set(keys)) == len(keys)
    for bad in (again[0], trial[0]):
        with pytest.raises(R.BadRuns, match="only main runs"):
            R.relaunch_row(bad)
    with pytest.raises(R.BadRuns, match="rows for"):
        R.main_rows(sel, layout[:-8])


def test_by_instance_refuses_a_mix():
    sel = read_sel(selection_record(20))
    main, trial = R.main_rows(sel, layout_rows(20)), R.trial_rows(sel)
    with pytest.raises(R.BadRuns, match="don't share"):
        R.by_instance(main + trial)
    with pytest.raises(R.BadRuns, match="one instance and position"):
        R.by_instance([main[0], dict(main[1], position=0)])
    assert R.by_instance([]) == []


ROW_CHANGES = {
    "a key less": lambda r: r.pop("pair"),
    "a key more": lambda r: r.update(extra=1),
    "stage": lambda r: r.update(stage="sample"),
    "run id": lambda r: r.update(run_id=r["run_id"] + "x"),
    "relaunch of": lambda r: r.update(relaunch_of=r["run_id"]),
    "condition": lambda r: r.update(condition="twin"),
    "position": lambda r: r.update(position=8),
    "position below 0": lambda r: r.update(position=-1),
    "seed as text": lambda r: r.update(seed=str(r["seed"])),
    "task order": lambda r: r.update(task_order=(r["task_order"] or 0) + 1),
    "pair": lambda r: r.update(pair=r["pair"] + 1),
    "a seed of another rule, with its id": lambda r: r.update(
        seed=1300, run_id=re.sub("s1[0-9]+", "s1300", r["run_id"]), relaunch_of=None),
}


@pytest.mark.parametrize("case", ROW_CHANGES)
def test_check_row_refuses(case):
    sel = read_sel(selection_record(22))
    main = R.main_rows(sel, layout_rows(20))[5]
    for row in (main, R.trial_rows(sel)[1], R.relaunch_row(main)):
        R.check_row(row)
        bad = copy.deepcopy(row)
        ROW_CHANGES[case](bad)
        with pytest.raises(R.BadRuns):
            R.check_row(bad)


def test_s3_key():
    assert R.s3_key("trial", "j5trial_judge_a_s1690") == "e1/j5/trial/j5trial_judge_a_s1690"
    for bad in (("sample", "x"), ("main", "../x"), ("main", "")):
        with pytest.raises(R.BadRuns):
            R.s3_key(*bad)


# ------------------------------------------------------------------------------------------
# the author's answers on runs that may have finished
LAUNCHED = [{"run_id": "j5trial_judge_a_s1690", "stage": "trial"}, {"run_id": "j5_judge_b_s1600", "stage": "main"},
            {"run_id": "j5_judge_c_s1604", "stage": "main"}, {"run_id": "j5_judge_b_s1600_r1", "stage": "relaunch"}]


def answer(**kw):
    return dict({"run_id": "j5_judge_b_s1600", "decision": "lost", "words": '2027-01-07 "count it as lost"',
                 "utc": "2027-01-07T09:00:00Z"}, **kw)


def test_the_authors_answers(tmp_path):
    f = tmp_path / "decisions.json"
    assert R.read_decisions(f, LAUNCHED) == {}
    for rows, want in (([], {}), ([answer()], {"j5_judge_b_s1600": "lost"}),
                       ([answer(words='2027-01-07 "no, do not relaunch it, count it as lost"')],
                        {"j5_judge_b_s1600": "lost"}),
                       ([answer(decision="relaunch"), answer(run_id="j5_judge_b_s1600_r1"),
                         answer(run_id="j5trial_judge_a_s1690")],
                        {"j5_judge_b_s1600": "relaunch", "j5_judge_b_s1600_r1": "lost",
                         "j5trial_judge_a_s1690": "lost"})):
        f.write_text(json.dumps(rows))
        assert R.read_decisions(f, LAUNCHED) == want


@pytest.mark.parametrize("rows,why", [
    ({}, "isn't a list"), ([[]], "row 1, doesn't hold the four texts"), ([answer(note="x")], "the four texts"),
    ([{k: v for k, v in answer().items() if k != "utc"}], "the four texts"), ([answer(run_id=None)], "four texts"),
    ([answer(decision=["lost"])], "the four texts"), ([answer(decision="Lost")], "isn't relaunch or lost"),
    ([answer(), answer(run_id="j5_judge_c_s1604", decision="")], "row 2, has a decision"),
    ([answer(words="")], "its words cell is empty"), ([answer(words='"count it as lost"')], "no YYYY-MM-DD date"),
    ([answer(words="2027-01-07 count it as lost")], "no quoted words"),
    ([answer(words='2027-01-07 "yes", pending')], "says 'pending'"),
    ([answer(utc="2027-01-07")], "no real UTC time"), ([answer(utc="2027-02-30T09:00:00Z")], "no real UTC time"),
    ([answer(utc="2027-01-07T09:00:00+00:00")], "no real UTC time"),
    ([answer(run_id="j5_judge_d_s1608")], "names 'j5_judge_d_s1608', and no launch record has that run id"),
    ([answer(), answer(decision="relaunch")], "row 2, names j5_judge_b_s1600 a second time"),
    ([answer(run_id="j5_judge_b_s1600_r1", decision="relaunch")], "a relaunch run, and only main runs are"),
    ([answer(run_id="j5trial_judge_a_s1690", decision="relaunch")], "a trial run, and only main runs are")])
def test_an_answer_that_doesnt_read_refuses(tmp_path, rows, why):
    f = tmp_path / "decisions.json"
    f.write_text(json.dumps(rows))
    with pytest.raises(R.BadRuns, match=re.escape(why)):
        R.read_decisions(f, LAUNCHED)
    f.write_text('[{"run_id": "a", "run_id": "b"}]')
    with pytest.raises(R.BadRuns, match="isn't valid JSON"):
        R.read_decisions(f, LAUNCHED)


# ------------------------------------------------------------------------------------------
# the public-file rules, for the files of this part of the folder
OWN = ["j5_runs.py", "j5_job.py", "README.md", "tests/conftest.py", "tests/test_j5_runs.py", "tests/test_j5_job.py"]
BANNED = [w[::-1] for w in ("RLMT", "SPIrueN", "RLCI", "LMCI", "varaa", "hahS", "sresU\\:C", "lanruoj", "ecnerefnoc",
                            "/sresu/", "/emoh/")]
PATTERNS = [re.compile(r"\b[A-Za-z]:[\\/]\w"), re.compile(r"~[\\/]"), re.compile(r"[\w.+-]+@[\w-]+\.[\w.]+"),
            re.compile(r"\b\d{12}\b"), re.compile(r"(?<![\w/])pape[r]/"), re.compile(r"\bar[n]:|\bAKI[A]")]
CHOICE = ("DELEGATED 2026-12-22: chosen by the assistant on the author's instruction; the author hasn't read the "
          "final text and can veto it.")


@pytest.mark.parametrize("name", OWN)
def test_public_rules(name):
    raw = (LANE / name).read_bytes()
    assert b"\r" not in raw, "CR found"
    text = raw.decode("ascii")
    assert text.endswith("\n")
    for i, line in enumerate(text.split("\n"), 1):
        assert len(line) <= 118, "line %d has %d characters" % (i, len(line))
        assert line == line.rstrip() and "\t" not in line, "line %d has trailing space or a tab" % i
    low = text.lower()
    for w in BANNED:
        assert w.lower() not in low, "a banned word (reversed: %s)" % w[::-1]
    for pat in PATTERNS:
        m = pat.search(text)
        assert m is None, "pattern %s at offset %d" % (pat.pattern, m.start())
    if name != "tests/conftest.py":                      # its text is shared, and holds no choice of its own
        assert CHOICE in " ".join(text.split())


def test_the_patterns_catch_what_they_should():
    colon, bs = chr(58), chr(92)
    hits = ["D" + colon + bs + "x", "~" + bs + "x", "a.b" + chr(64) + "c.org", "1" * 12, "see paper" + "/x",
            "ar" + "n" + colon + "aws"]
    assert all(any(p.search(h) for p in PATTERNS) for h in hits)
    assert not any(p.search(m) for p in PATTERNS for m in ("https" + colon + "//x", "1" * 11, "newspaper" + "/x"))


def test_the_readme():
    text = (LANE / "README.md").read_text(encoding="ascii")
    assert text.count("\n") <= 80
    for need in ("Nothing in this folder has run", "J5_POOL_DIR", "runs/j5/", "What differs from an E1b run"):
        assert need in text, need
