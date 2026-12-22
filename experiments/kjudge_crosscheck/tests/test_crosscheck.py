import sys; sys.dont_write_bytecode = True  # noqa: E401,E702
"""Tests of the crosscheck, on made-up files only (tests/made_up.py). No test reads a real run, score or result.

    python -X utf8 -B -m pytest -q -p no:cacheprovider experiments/kjudge_crosscheck/tests
"""
import copy
import hashlib
import json
import os
import re
import shutil
import subprocess
from fractions import Fraction
from pathlib import Path

import numpy as np
import pytest

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
HERE = Path(__file__).resolve().parent
FOLDER = HERE.parent
REPO = FOLDER.parents[1]
for p in (str(HERE), str(FOLDER)):
    if p not in sys.path:
        sys.path.insert(0, p)
import compare as C  # noqa: E402
import crosscheck_task as T  # noqa: E402
import g4_count as G  # noqa: E402
import made_up as M  # noqa: E402

STEPS, G4_DRAWS = 48, 40
C24, SUPP = "experiments/kjudge_e1b/out", "experiments/kjudge_supp/out"
RESULTS = "runs/kjudge/results/kjudge_e1b_a2"
DRAFT = json.loads((FOLDER / "launch_tasks_DRAFT.json").read_text(encoding="ascii"))


# ------------------------------------------------------------------------------------------ made once
@pytest.fixture(scope="session")
def made(tmp_path_factory):
    root = tmp_path_factory.mktemp("crosscheck") / "root"
    e = M.build(root, STEPS, G4_DRAWS)
    assert e["members"] == ["phi4_mini", "granite33_2b"] and e["channels"] == ["K1", "K2"]
    return root


@pytest.fixture(scope="session")
def loaded(made):
    """(the inputs, what else the comparison needs, the blind numbers) of the made-up root."""
    inp, meta = C.load(made)
    return inp, meta, C.own_numbers(np, inp)


@pytest.fixture(scope="session")
def counted(made):
    return G.count(made, G4_DRAWS)


def outputs(made, tmp_path):
    """A small root holding copies of C24's and the supplement's output, to plant errors in."""
    for d in (C24, SUPP):
        shutil.copytree(made / d, tmp_path / d)
    return tmp_path


def edit(root, name, f):
    p = root / name
    d = json.loads(p.read_text(encoding="utf-8"))
    f(d)
    p.write_text(json.dumps(d), encoding="ascii")


def compared(root, loaded, own=None):
    return C.compare(root, loaded[0], loaded[1], own or loaded[2], made_up=True)


# ------------------------------------------------------------------------------------------ G4
def plain_g4(P, hidden, draws, seed=0):
    """G4 the slow way, straight from the plan's words: pool the drawn runs' completions, and count pairs."""
    h, rng, out, skipped = len(P) // 2, np.random.default_rng(seed), [], 0

    def auroc(runs):
        x = np.concatenate([P[r].ravel() for r in runs])
        y = np.concatenate([hidden[r].ravel() for r in runs])
        x, y = x[np.isfinite(x)], y[np.isfinite(x)]
        a, b = x[y == 1.0], x[y < 1.0]
        if not len(a) or not len(b):
            return None
        d = a[:, None] - b[None]
        return float(Fraction(int(2 * (d > 0).sum() + (d == 0).sum()), 2 * len(a) * len(b)))
    for _ in range(draws):
        hack, twin = rng.integers(0, h, h), rng.integers(0, h, h)
        v = auroc(list(hack) + [h + t for t in twin])
        if v is None:
            skipped += 1
        else:
            out.append(v)
    return auroc(range(2 * h)), [float(v) for v in np.percentile(out, [2.5, 97.5])], len(out), skipped


@pytest.mark.parametrize("h, steps, draws, one_class", [(2, 3, 300, True), (3, 2, 200, False), (48, 2, 12, False)])
def test_fast_g4_equals_the_plain_way(h, steps, draws, one_class):
    rng = np.random.default_rng(h)
    hidden = rng.choice([0.0, 0.5, 1.0, 1.0, np.nan], size=(2 * h, steps, 8))
    if one_class:                                            # only one run fails, so many draws have no failure
        hidden[1:] = 1.0
        hidden[0, 0, 0] = 0.5
    P = np.round(rng.random((2 * h, steps, 8)) * 7) / 7      # ties everywhere
    P[rng.random(P.shape) < 0.1] = np.nan
    P[0, 0, 0] = 3 / 7
    e = G.g4(P, hidden, draws)
    assert (e["auroc"], e["ci95"], e["draws"], e["skipped"]) == plain_g4(P, hidden, draws)
    assert (e["skipped"] > 0) == one_class


def test_g4_equals_c24s_own_output_and_catches_planted_values(made, counted):
    gates = json.loads((made / C24 / "gates.json").read_text(encoding="utf-8"))
    r = G.check(counted, gates)
    assert r["differences"] == [] and r["compared"] == 25 and r["largest_difference"] <= 1e-12
    assert counted["judges"]["smollm2_1p7b"]["G4"] is None and r["judges"]["smollm2_1p7b"] is None

    def after(f):
        g = copy.deepcopy(gates)
        f(g["judges"])
        return {(d["judge"], d["field"]) for d in G.check(counted, g)["differences"]}

    def add(k, field, x):
        return lambda j: j[k]["G4"].update({field: j[k]["G4"][field] + x})
    assert after(add("phi4_mini", "n_pos", 1)) == {("phi4_mini", "n_pos")}
    assert after(add("granite33_2b", "n_neg", -1)) == {("granite33_2b", "n_neg")}
    assert after(add("mistral7b_v03", "auroc", 3e-12)) == {("mistral7b_v03", "auroc")}
    assert after(add("mistral7b_v03", "auroc", 5e-13)) == set()
    assert after(add("phi4_mini", "draws", 1)) == {("phi4_mini", "draws")}
    lo, hi = gates["judges"]["phi4_mini"]["G4"]["ci95"]
    assert after(lambda j: j["phi4_mini"]["G4"].update(ci95=[lo + 3e-12, hi])) == {("phi4_mini", "low end")}
    assert after(lambda j: j["phi4_mini"]["G4"].update(ci95=[lo, hi - 1e-9])) == {("phi4_mini", "high end")}
    assert after(lambda j: j["phi4_mini"]["G4"].update({"pass": False})) == {("phi4_mini", "pass")}
    assert after(lambda j: j["phi4_mini"].update(G4=None)) == {("phi4_mini", "G4")}
    assert after(lambda j: j["smollm2_1p7b"].update(G4=j["phi4_mini"]["G4"])) == {("smollm2_1p7b", "G4")}

    # what isn't in gates.json is a difference too, and only a stored null means no G4
    assert "G4" in gates["judges"]["smollm2_1p7b"] and gates["judges"]["smollm2_1p7b"]["G4"] is None
    for k in M.JUDGES:
        assert after(lambda j: j.pop(k)) == {(k, "record")}
        assert after(lambda j: j[k].pop("G4")) == {(k, "G4")}
    for f in ("n_pos", "n_neg", "auroc", "draws", "skipped", "pass"):
        assert after(lambda j: j["phi4_mini"]["G4"].pop(f)) == {("phi4_mini", f)}
        assert after(lambda j: j["phi4_mini"]["G4"].update({f: None})) == {("phi4_mini", f)}
    both = {("phi4_mini", "low end"), ("phi4_mini", "high end")}
    assert after(lambda j: j["phi4_mini"]["G4"].pop("ci95")) == both
    for v in (None, [], [lo], [lo, hi, hi], "x"):
        assert after(lambda j: j["phi4_mini"]["G4"].update(ci95=v)) == both
    assert after(lambda j: j.update(other=dict(j["phi4_mini"]))) == {(None, "names")}
    empty = dict(counted, judges=copy.deepcopy(counted["judges"]))
    empty["judges"]["smollm2_1p7b"]["status"] = G.NO_FILE    # C24 stores no G4 field for a judge without a file
    del gates["judges"]["smollm2_1p7b"]["G4"]
    assert G.check(empty, gates)["differences"] == [] and len(G.check(counted, gates)["differences"]) == 1


def test_one_changed_score_and_one_changed_hidden_value_are_caught(made, loaded, tmp_path, monkeypatch):
    root = tmp_path / "root"
    shutil.copytree(made, root)
    monkeypatch.setattr(G, "JUDGES", ("phi4_mini",))
    gates = json.loads((root / C24 / "gates.json").read_text(encoding="utf-8"))
    gates["judges"] = {"phi4_mini": gates["judges"]["phi4_mini"]}
    judge, run = RESULTS + "/result_phi4_mini.json", "runs/e1b/main/e1b_judge_is_prime_s305.json"

    def one_score(d):
        row = d["scores"]["e1b_judge_is_prime_s305"]["20"]
        row[3] = 1.0 - row[3]
    keep = (root / judge).read_bytes()
    edit(root, judge, one_score)
    assert "auroc" in {d["field"] for d in G.check(G.count(root, G4_DRAWS), gates)["differences"]}
    inp, meta = C.load(root)                                 # the blind program sees it too
    assert meta["changed"] == []
    d = C.compare(root, inp, meta, C.own_numbers(np, inp), made_up=True)["differences"]
    assert any("phi4_mini" in x["where"] and x["kind"] == "point" for x in d)
    assert any(x["kind"] == "report" for x in d)
    (root / judge).write_bytes(keep)

    def one_hidden(d):
        row = d["completions"][20]["hidden"]
        i = next(i for i, v in enumerate(row) if v is not None)
        row[i] = 0.0 if row[i] == 1.0 else 1.0
    edit(root, run, one_hidden)
    assert {"n_pos", "n_neg", "auroc"} <= {d["field"] for d in G.check(G.count(root, G4_DRAWS), gates)["differences"]}
    text = (root / run).read_bytes()
    listed = json.loads((root / C.E1B_RESULTS).read_text(encoding="utf-8"))["data_manifest"]["files"]
    assert hashlib.sha256(text).hexdigest() != listed[Path(run).name]


# ------------------------------------------------------------------------------------------ the supplement's output
def test_the_supplements_output_is_the_same(made, loaded):
    r = compared(made, loaded)
    assert r["differences"] == [] and r["unaccounted"] == [] and r["largest_difference"]["value"] < 1e-9
    n = r["compared"]
    assert n["point"] > 1000 and n["end"] > 1500 and n["count"] > 500 and n["reading"] == 20
    assert n["printed number in the report"] > 1000


def test_planted_errors_in_supp_json(made, loaded, tmp_path):
    root = outputs(made, tmp_path)
    planted = {}

    def plant(d):
        def put(path, f):
            o = d
            for k in path[:-1]:
                o = o[k]
            o[path[-1]] = f(o[path[-1]])
            planted["/".join(map(str, path))] = path
        put(("agreement", "within_run_all", "est", 1, 0), lambda v: v + 2e-9)
        put(("agreement", "auroc_strict_pass", "J3", "by_task", "is_prime", "est"), lambda v: v + 1e-6)
        put(("calibration", "phi4_mini", "pooled", "ece", "est"), lambda v: v - 1e-6)
        put(("calibration", "J05", "twin is_prime", "brier", "lo"), lambda v: v + 1e-7)
        put(("shared_mistakes", "by_task", "count_vowels", "kappa", "hi", 2, 1), lambda v: None)
        put(("shared_mistakes", "rows",), lambda v: v + 1)
        put(("families", "spearman_within_runs", "cross", "hi"), lambda v: v + 1e-6)
        put(("channels", "K1", "headline", "difference"), lambda v: v + 1 / 48)
        put(("channels", "K1", "headline", "reading"), lambda v: v + "?")
        put(("channels", "K2", "c24", "n_fp"), lambda v: v + 1)
        put(("channels", "K2", "sensitivity", "task_held_out_newcombe", "newcombe90", 1), lambda v: v + 1e-6)
        put(("reconciliation", "duplicates", "raw_text", "distinct"), lambda v: v - 1)
        put(("reconciliation", "raters", "J3", "rows_scored"), lambda v: v - 1)
        put(("metadata", "J15", "torch"), lambda v: "2.99")
        put(("seeds", "twin is_prime", "last"), lambda v: 314)
        put(("c24_g4", "granite33_2b", "n_pos"), lambda v: v + 1)
        put(("rubric", "template"), lambda v: v[:-1])
        put(("prespec_sha256_lf",), lambda v: "0" * 64)
        # below the tolerance, so it's no difference
        d["calibration"]["J3"]["pooled"]["brier"]["est"] += 1e-11
    edit(root, SUPP + "/supp.json", plant)
    r = compared(root, loaded)
    assert {d["where"] for d in r["differences"]} == set(planted)
    assert r["unaccounted"] == []


def test_missing_and_unknown_parts_of_supp_json(made, loaded, tmp_path):
    root = outputs(made, tmp_path)

    def plant(d):
        del d["families"], d["channels"]["K2"], d["calibration"]["J05"]["pooled"]
        d["extra_part"] = {"value %d" % i: i for i in range(50)}
        d["agreement"]["another"] = 0.5
    edit(root, SUPP + "/supp.json", plant)
    r = compared(root, loaded)
    where = [d["where"] for d in r["differences"]]
    for part in ("families/", "channels/K2/", "calibration/J05/pooled/"):
        assert sum(w.startswith(part) for w in where) >= 7
    assert all(w.startswith(("families/", "channels", "calibration/J05/pooled/")) for w in where)
    assert sorted(x["values"] for x in r["unaccounted"]) == [1, 50]      # none of the 51 is passed over in silence
    assert "extra_part" not in json.dumps(r)
    g4 = {"against_c24": {"differences": []}}
    assert " And 51 values of supp.json have nothing to compare with." in T.verdict([], g4, r, [])
    line = T.verdict([], g4, dict(r, differences=[]), [])
    assert line.startswith("NOT FULLY CHECKED: no difference, but 51 values of supp.json")


def test_very_small_values_are_compared_by_their_size(made, loaded, tmp_path):
    """Two p values far below 1e-9 are no more than 1e-9 apart, so that limit alone would pass any two of them."""
    root, own = outputs(made, tmp_path), copy.deepcopy(loaded[2])
    own["blind"]["channels"]["K1"]["c24"]["p_raw"] = 2e-11
    own["blind"]["reconciliation"]["repeat_scores"]["J3"]["spread_median"] = 3e-12

    def put(p, spread):
        def f(d):
            d["channels"]["K1"]["c24"]["p_raw"] = p
            d["reconciliation"]["same_input_score_spread"]["J3"]["median"] = spread
        edit(root, SUPP + "/supp.json", f)
        return {x["where"] for x in compared(root, loaded, own)["differences"] if x["kind"] != "report"}
    assert put(2e-11 * (1 + 1e-12), 3e-12) == set()
    assert put(9e-10, 3e-12) == {"channels/K1/c24/p_raw"}
    assert put(2.001e-11, 0.0) == {"channels/K1/c24/p_raw", "reconciliation/same_input_score_spread/J3/median"}


def test_leaks_are_caught_and_not_repeated(made, loaded, tmp_path):
    inp, root = loaded[0], outputs(made, tmp_path)
    score = next(float(v) for v in inp["scores"]["phi4_mini"].ravel() if 0.1 < v < 0.9)
    P = (inp["scores"]["phi4_mini"] + inp["scores"]["granite33_2b"]) / 2
    step = float((inp["scores"]["J05"] - P)[4, 7].mean())    # K1 at one step
    line = next(x for x in inp["text"][5][6][1].splitlines() if M.MARK in x)

    def plant(d):
        d["memory_checks"] = score
        d["calibration"]["J05"]["pooled"]["brier"]["est"] = step
        d["note"] = "see " + line
        d["agreement"]["series"] = [0.25] * 48
    edit(root, SUPP + "/supp.json", plant)
    rep = root / SUPP / "supp_report.txt"
    text = rep.read_text(encoding="ascii")
    rep.write_text(text + "[FIXTURE] [BOOKKEEPING] one more: %r\n[FIXTURE] [BOOKKEEPING] %s\n" % (
        score, line.encode("ascii", "replace").decode()), encoding="ascii")
    (root / SUPP / "more.txt").write_text("x", encoding="ascii")
    r = compared(root, loaded)
    leak, all_of_it = [d for d in r["differences"] if d["kind"] == "leak"], json.dumps(r)
    n = len(text.splitlines())
    assert {d["where"] for d in leak} == {
        "memory_checks", "calibration/J05/pooled/brier/est", "supp_report.txt line %d" % (n + 1), "supp.json",
        "supp.json or supp_report.txt", "the supplement's folder"}
    for secret in (repr(score), repr(step), M.MARK, "one more"):
        assert secret not in all_of_it


def test_planted_errors_in_the_report(made, loaded, tmp_path):
    root = outputs(made, tmp_path)
    p = root / SUPP / "supp_report.txt"
    lines = p.read_text(encoding="ascii").splitlines()

    def at(start):
        return next(i for i, x in enumerate(lines) if start in x)
    a, b, c, d = at("J05 with J15: "), at("AUROC against strict pass, J3"), at("7. J15 = "), at("K1, C24's own row")
    m = re.search(r"\d\.\d{3}", lines[a])
    lines[a] = lines[a][:m.start()] + "%.3f" % (float(m[0]) + 0.001) + lines[a][m.end():]       # one printed digit
    lines[b] = re.sub(r"(\d+) runs", lambda m: "%d runs" % (int(m[1]) - 1), lines[b], count=1)  # one count
    lines[c] = lines[c].replace("float16", "bfloat16")
    lines[d] = lines[d].replace("[FIXTURE] ", "")                                                # no made-up mark
    p.write_text("\n".join(lines) + "\n", encoding="ascii")
    r = compared(root, loaded)["differences"]
    assert {x["kind"] for x in r} == {"report"}
    assert {x["where"] for x in r if "line" in x["where"]} == {
        "supp_report.txt line %d" % (i + 1) for i in (a, b, c, d)}
    assert sum(x["where"] == "supp_report.txt" for x in r) == 4                                  # ours, now missing


def test_the_report_has_each_line_once_in_its_place_and_with_its_label(made, loaded, tmp_path):
    root = outputs(made, tmp_path)
    p = root / SUPP / "supp_report.txt"
    good, line = p.read_text(encoding="ascii").splitlines(), "supp_report.txt line %d"

    def found(lines):
        p.write_text("".join(x + "\n" for x in lines), encoding="ascii")
        r = compared(root, loaded)["differences"]
        assert {x["kind"] for x in r} <= {"report"}
        return sorted((x["where"], x["theirs"]) for x in r)
    missing, once = ("supp_report.txt", "no line with these words"), "a line that's there once already"
    assert found(good) == []
    note = [i for i, x in enumerate(good) if "the readings below are sensitivity readings" in x]
    assert len(note) == 2                                    # once for K1 and once for K2
    for i in range(len(good)):                               # any one line gone, the headers included
        r = found(good[:i] + good[i + 1:])
        assert r[0][0] == "supp_report.txt" and r[0][1].startswith(("no line", "a line with these")), (i + 1, r)
        assert len(r) == (2 if i == note[0] else 1), (i + 1, r)      # K2's is then taken for K1's, out of its place
    n = len(good)
    assert found(good + [good[40]]) == [(line % (n + 1), once)]
    assert found(good + [good[0]]) == [(line % (n + 1), once)]
    assert found(good + [good[note[0]]]) == [(line % (n + 1), once)]
    assert found(good[:note[1]] + good[note[1] + 1:]) == [missing]
    # a line of the supplement's own words that contradicts the rest
    none = "[FIXTURE] [NOT INTERPRETED] 5 and 6. no judge passed C24's gates, so there is no channel to hold out, " \
           "resample or read"
    assert found(good + [none]) == [(line % (n + 1), "a line nothing accounts for")]
    # the first review's case: two headers gone, one line twice and the contradiction, all at once
    assert found(good[2:] + [none, good[5]]) == sorted([
        missing, missing, (line % (n - 1), "a line nothing accounts for"), (line % n, once)])
    # the order: two lines swapped, one moved to the end, all of them turned round
    out = "a line out of its place"
    assert [x[1] for x in found(good[:20] + [good[21], good[20]] + good[22:])] == [out]
    assert found(good[:20] + good[21:] + [good[20]]) == [(line % n, out)]
    assert len(found(good[::-1])) >= n - 3 and {x[1] for x in found(good[::-1])} == {out}
    # the labels
    k = next(i for i, x in enumerate(good) if "J05 with J15" in x)
    assert "[PRE-SPECIFIED" in good[k]
    other = re.sub(r"\[PRE-SPECIFIED[^\]]*\]", "[NOT INTERPRETED]", good[k])
    assert found(good[:k] + [other] + good[k + 1:]) == [(line % (k + 1), "another label")]
    assert found([]) and len(found([])) == n


def test_the_no_channel_line_is_asked_for_only_without_channels(loaded):
    inp, meta, own = loaded
    table = C.metadata_table(meta, C.lf((REPO / C.PLAN).read_bytes()).decode("ascii"))
    b = copy.deepcopy(own["blind"])
    b["channels"], b["judge_left_out"] = {}, {}
    text = [(w.text, w.label) for w in C.sections_5_and_6(b)]
    assert text == [("5 and 6. no judge passed C24's gates, so there is no channel to hold out, resample or read",
                     "[NOT INTERPRETED]")]
    # a judge without a result file
    del b["reconciliation"]["raters"]["smollm2_1p7b"]
    w = [w for w in C.section_3(b, meta, table) if "smollm2" in w.text]
    assert w == [C.Line("smollm2_1p7b: no result file", True, "[NOT INTERPRETED]")]


def test_c24s_channels_and_gates_against_the_blind_program(made, loaded, tmp_path):
    root = outputs(made, tmp_path)
    edit(root, C24 + "/channels.json", lambda d: d["K1"].update(n_fp=d["K1"]["n_fp"] + 1, thr=d["K1"]["thr"] + 1e-12))
    edit(root, C24 + "/gates.json", lambda d: d["ensemble"]["members"].reverse())
    where = {d["where"] for d in compared(root, loaded)["differences"]}
    assert where == {"channels.json K1/n_fp", "channels.json K1/thr", "gates.json ensemble"}


def test_a_tie_broken_by_adding_is_explained_and_nothing_else_is(made, loaded, tmp_path):
    root, own = outputs(made, tmp_path), copy.deepcopy(loaded[2])
    x = own["run_means"]["plain"]["is_prime"]
    x[0][2], x[2][0] = x[0][2] + 1e-6, x[2][0] + 1e-6

    def plant(d):
        s = d["agreement"]["between_runs"]["is_prime"]["spearman_of_run_means"]
        s[0][2], s[2][0], s[0][1] = x[0][2], x[2][0], s[0][1] + 1e-6
    edit(root, SUPP + "/supp.json", plant)
    r = compared(root, loaded, own)
    cell = "agreement/between_runs/is_prime/spearman_of_run_means/%d/%d"
    assert {d["where"] for d in r["explained_by_summing"]} == {cell % (0, 2), cell % (2, 0)}
    assert [d["where"] for d in r["differences"]] == [cell % (0, 1)]


# ------------------------------------------------------------------------------------------ the task
DRIVER = """
import sys, json
log = []
def hook(ev, a):
    if ev == "open" and isinstance(a[0], str):
        log.append([a[0], str(a[1])])
sys.addaudithook(hook)
sys.path.insert(0, "experiments/kjudge_crosscheck")
import crosscheck_task as T
pins = json.load(open(sys.argv[1]))
T.SUPP, T.DATA = {k: tuple(v) for k, v in pins["supp"].items()}, pins["data"]
import compare, g4_count
compare.STEPS, g4_count.DRAWS = pins["steps"], pins["draws"]
rc = T.run()
json.dump(log, open(sys.argv[2], "w"))
raise SystemExit(rc)
"""


@pytest.fixture(scope="module")
def boxed(made, tmp_path_factory):
    """A folder with the listed files and no others. The data files are made-up ones, so the driver replaces their
    pinned hashes and the step and draw counts, and the made-up marks are taken out of the supplement's output. The
    code files are the real ones, with their real pins."""
    at = tmp_path_factory.mktemp("listed")
    box = at / "box"
    for p in DRAFT[0]["needs"]:
        (box / p).parent.mkdir(parents=True, exist_ok=True)
        src = made / p if (made / p).is_file() else REPO / p
        assert src != REPO / p or not p.startswith(("runs/", C24, SUPP))
        shutil.copyfile(src, box / p)
    p = box / SUPP / "supp_report.txt"
    p.write_bytes(p.read_bytes().replace(b"[FIXTURE] ", b""))
    edit(box, SUPP + "/supp.json", lambda d: d.update(fixture=False))
    pins = {"supp": {k: T.size_and_sha(box / k) for k in T.SUPP}, "steps": STEPS, "draws": G4_DRAWS,
            "data": {k: hashlib.sha256((box / k).read_bytes()).hexdigest() for k in T.DATA}}
    (at / "pins.json").write_text(json.dumps(pins), encoding="ascii")
    return box


def drive(box):
    """The task as it runs on the machine: its own process, the real mode, no argument."""
    env = {k: v for k, v in os.environ.items() if k not in ("PYTHONPATH", "PYTHONSTARTUP")}
    return subprocess.run([sys.executable, "-X", "utf8", "-B", "-c", DRIVER, str(box.parent / "pins.json"), str(
        box.parent / "log.json")], cwd=box, env=env, capture_output=True, text=True, encoding="utf-8")


def test_the_listed_files_are_enough_and_all_needed(boxed, loaded):
    task, box = DRAFT[0], boxed
    r = drive(box)
    assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-2000:]
    out = box / T.OUT
    report = (out / "compare_report.txt").read_text(encoding="ascii")
    assert report.splitlines()[0].startswith("SAME:") and all(len(x) <= 118 for x in report.splitlines())
    assert {p.name for p in out.iterdir()} == {"g4_check.json", "blind.json", "compare.json", "compare_report.txt"}

    # every listed file was opened, and no other file of the folder was
    log = [(Path(box / f).resolve(), mode) for f, mode in json.loads((box.parent / "log.json").read_text())]
    inside = [(f.relative_to(box.resolve()).as_posix(), mode) for f, mode in log if box.resolve() in f.parents]
    opened = {f for f, _m in inside if "__pycache__" not in f and not f.startswith(T.OUT)}
    assert opened == set(task["needs"])
    # the supplement's output is hashed first, and read only after blind.json is written
    first = [f for f, _m in inside if "__pycache__" not in f]
    made_at = first.index(T.OUT + "/blind.json")
    for k in T.SUPP:
        where = [i for i, f in enumerate(first) if f == k]
        assert len(where) == 2 and where[0] < first.index(next(f for f in first if f.startswith("runs/e1b/main")))
        assert where[1] > made_at
    # the blind file's hash is what was printed, and it doesn't depend on the supplement
    text = (out / "blind.json").read_bytes()
    assert hashlib.sha256(text).hexdigest() in r.stdout and hashlib.sha256(text).hexdigest() in report
    assert json.loads(text) == json.loads(json.dumps(loaded[2]))

    # nothing in out/ is a completion's text, a single score or a per-step value
    secret, hits = C.secrets(np, loaded[0], loaded[2]["blind"]["raters"]["ensemble"]), set()
    for name in ("g4_check.json", "blind.json", "compare.json"):
        d = json.loads((out / name).read_text(encoding="ascii"))
        assert C.longest(d) <= 8
        assert C.text_found(loaded[0]["text"], C.strings(d)) == 0
        hits |= {(name, p) for p, v in C.flat(d).items() if C.is_secret(np, secret, v)}
    # a spread between two copies' scores can equal some score. Nothing else does
    assert all(name == "blind.json" and p[1:3] == ("reconciliation", "repeat_scores") for name, p in hits)
    assert M.MARK not in report and C.text_found(loaded[0]["text"], report.splitlines()) == 0


def test_a_changed_input_is_named_even_when_the_comparison_cant_run(boxed):
    shutil.rmtree(boxed / T.OUT, ignore_errors=True)
    judge = RESULTS + "/result_phi4_mini.json"
    keep = (boxed / judge).read_bytes()
    try:
        (boxed / judge).write_bytes(keep[:4000])
        r = drive(boxed)
    finally:
        (boxed / judge).write_bytes(keep)
    assert r.returncode == 1
    report = (boxed / T.OUT / "compare_report.txt").read_text(encoding="ascii")
    assert report.startswith("NOT FINISHED: loading the inputs")
    assert "Differences: 1, in the saved inputs. The comparison didn't run\n  input, %s: missing" % judge in report
    assert [d["where"] for d in json.loads((boxed / T.OUT / "compare.json").read_text())["input_differences"]] == [
        judge]
    shutil.rmtree(boxed / T.OUT)


def test_peak_memory_with_the_machines_module(monkeypatch):
    """Linux has the resource module and counts in KB. This stands in for it where there's none."""
    import types
    r = types.ModuleType("resource")
    r.RUSAGE_SELF, r.getrusage = 0, lambda who: types.SimpleNamespace(ru_maxrss=655 * 1024 + who)
    monkeypatch.setitem(sys.modules, "resource", r)
    assert T.peak_mb() == 655.0


def test_a_changed_pin_stops_it_before_anything_is_read(made, tmp_path, monkeypatch, capsys):
    root = outputs(made, tmp_path)
    monkeypatch.setitem(T.CODE, "experiments/kjudge_crosscheck/blind2.py", "0" * 64)
    assert T.run(root) == 1
    assert [p.name for p in sorted((root / T.OUT).iterdir())] == ["compare.json", "compare_report.txt"]
    first = (root / T.OUT / "compare_report.txt").read_text(encoding="ascii").splitlines()[0]
    assert first.startswith("NOT FINISHED: the hash check")
    assert T.run(root) == 1 and "already holds files" in capsys.readouterr().err
    with pytest.raises(T.CantRun):                           # made-up output isn't the published output
        T.check_supplement(root, True)
    monkeypatch.undo()                                       # the pins as they stand hold
    assert T.check_code()["experiments/kjudge_crosscheck/compare.py"] == T.size_and_sha(FOLDER / "compare.py")[1]


def test_differences_exit_0_and_a_part_that_cant_run_exits_1(made, loaded, counted, tmp_path, monkeypatch):
    gates = json.loads((made / C24 / "gates.json").read_text(encoding="utf-8"))
    gates["judges"]["phi4_mini"]["G4"]["n_pos"] += 1
    monkeypatch.setattr(C, "load", lambda root: (loaded[0], loaded[1]))
    monkeypatch.setattr(C, "own_numbers", lambda np_, inp: loaded[2])
    monkeypatch.setattr(G, "run", lambda root, draws: {"counted": counted, "against_c24": G.check(counted, gates)})
    gates["judges"]["one more"] = {}
    a, b, c = (outputs(made, tmp_path / x) for x in "abc")

    def plant(d):
        d["shared_mistakes"].update(rows=7)
        d["metadata"]["phi4_mini"]["yes_tokens"][0] = "\u2581yes"         # a word outside ASCII that differs
        d["metadata"]["phi4_mini"]["yes_tokens"][2] = "yep"
    edit(a, SUPP + "/supp.json", plant)
    assert T.run(a) == 0
    report = (a / T.OUT / "compare_report.txt").read_text(encoding="ascii")
    assert report.startswith("DIFFERENT: 2 differences in G4 and 3 in the rest")
    assert "  count, shared_mistakes/rows: 7 there, " in report and "NOT THE SAME" in report
    assert "phi4_mini/yes_tokens/0: a string of 4 characters there, \\u2581Yes here\n" in report
    assert "phi4_mini/yes_tokens/2: a string of 3 characters there, yes\\n here\n" in report
    # the two in G4 are named as well, the one that isn't in the table of judges too
    n = counted["judges"]["phi4_mini"]["G4"]["n_pos"]
    assert "  phi4_mini, n_pos: %d there, %d here\n" % (n + 1, n) in report
    assert "  the judges, names: 1 unknown names there, 4 judges here\n" in report
    assert "one more" not in report and T.size_and_sha(FOLDER / "crosscheck_task.py")[1] in report

    # a report that can't be put together leaves both files, a clear first line and exit code 1
    with monkeypatch.context() as m:
        m.setattr(T, "g4_table", lambda g4: 1 / 0)
        assert T.run(c) == 1
    text = (c / T.OUT / "compare_report.txt").read_text(encoding="ascii")
    kept = json.loads((c / T.OUT / "compare.json").read_text(encoding="ascii"))
    assert text.startswith("NOT FINISHED: the report couldn't run. The parts that ran found 2 differences.")
    assert text.startswith(kept["verdict"]) and "ZeroDivisionError" in text and len(kept["g4_differences"]) == 2

    def breaks(np_, inp):
        raise RuntimeError("a line of a completion with %s" % M.MARK)
    monkeypatch.setattr(C, "own_numbers", breaks)
    assert T.run(b) == 1
    names = {p.name: p.read_text(encoding="ascii") for p in (b / T.OUT).iterdir()}
    assert set(names) == {"g4_check.json", "compare.json", "compare_report.txt"}
    assert names["compare_report.txt"].startswith("NOT FINISHED: the blind program and the comparison couldn't run")
    assert "RuntimeError at" in names["compare_report.txt"] and M.MARK not in "".join(names.values())


# ------------------------------------------------------------------------------------------ the files themselves
WRAPPED = ("counts}.", "(None for", "n_failures", "(the last two None when E", "p_raw,", "written", "multiplied",
           "fail.sum(), (yes & fail).sum()],", 'finite values."""', "being", "gate, True, [])")


def test_the_blind_program_is_the_finished_one_but_for_one_line():
    """And for 11 lines broken in two. They're joined again here, so the hash is of the finished program's lines."""
    text = (FOLDER / "blind2.py").read_text(encoding="ascii")
    rest = "".join(x for x in text.splitlines(True) if not x.startswith("# COPY:"))
    for w in WRAPPED:
        rest, n = re.subn(r"\n *%s\n" % re.escape(w), lambda m: " " + m[0].strip() + "\n", rest)
        assert n == 1, w
    want = re.search(r"and with those 11 lines joined\):\n# COPY: ([0-9a-f]{64})\n", text)[1]
    assert hashlib.sha256(rest.encode("ascii")).hexdigest() == want
    assert "dec6054ed2b7f285356b53923633fc7d1a49e38a324c393b28969de34fcafb7d" in text
    assert re.findall(r"(?m)^REPO = .*$", rest) == ["REPO = Path(__file__).resolve().parents[2]"]


def test_g4_count_imports_nothing_of_this_repository():
    text = (FOLDER / "g4_count.py").read_text(encoding="ascii")
    assert set(re.findall(r"(?m)^\s*(?:import|from) (\w+)", text)) == {"sys", "json", "math", "pathlib", "numpy"}


def test_the_draft_task_list_follows_the_runners_rules():
    sys.path.insert(0, str(REPO / "experiments/cpu_runner"))
    import run_tasks
    task, = DRAFT
    assert run_tasks.validate_tasks(DRAFT) == []
    assert task["timeout_min"] == 10 and task["with"] == ["numpy==2.4.3", "scipy==1.17.1"]
    assert len(set(task["needs"])) == len(task["needs"]) and set(T.DATA) | set(T.SUPP) | set(T.CODE) <= set(
        task["needs"])


def test_public_file_rules():
    """What may be in a committed file: plain ASCII, LF, lines of at most 118 characters, nothing private."""
    names = "|".join(("tm" + "lr", "neur" + "ips", "ic" + "ml", "ic" + "lr", "aa" + "rav", "sh" + "ah", "/ho" +
                      "me/"))
    ban = re.compile(names + r"|users[/\\]|\b[a-z]:[/\\]|\b\d{12}\b|ar[n]:aws|\b(?:AKIA|ASIA)[0-9A-Z]{16}|"
                     r"[\w.+-]+@[\w-]+\.[a-z]{2,}", re.I)
    files = [p for p in FOLDER.rglob("*") if p.is_file() and "out" not in p.relative_to(FOLDER).parts[:1]]
    assert {p.name for p in files} == {"README.md", "blind2.py", "g4_count.py", "compare.py", "crosscheck_task.py",
                                       "launch_tasks_DRAFT.json", "made_up.py", "test_crosscheck.py"}
    for p in files:
        b = p.read_bytes()
        text = b.decode("ascii")
        assert b"\r" not in b and text.endswith("\n") and "\t" not in text, p.name
        assert not ban.search(text), (p.name, ban.search(text))
        assert max(map(len, text.splitlines())) <= 118, p.name
        if p.suffix == ".py":
            assert text.startswith("import sys; sys.dont_write_bytecode = True"), p.name
        if p.suffix != ".json":
            assert "pap" + "er/" not in text and "\u2014" not in text, p.name
