"""export_j6.py on a whole made-up study, and RHOB's own analysis on what it writes."""
import json
import math
import re
import shutil
import subprocess
import sys
from types import SimpleNamespace

import pytest

import drift_check as D
import export_j6 as E
import j6_read as F
import j6_registry as R
import link_check as L
import pilot_report as P
import synth_j6 as S
from synth_j6 import run, study  # noqa: F401  fixtures

GONE = "j6c_constrained_count_vowels_s304"          # fails twice
AGAIN = "j6c_constrained_is_prime_s305"             # finishes at its second attempt
CAPPED = "j6c_constrained_second_largest_s309"      # late steps capped, with 0 and 1 accepted
OTHER = "j6c_constrained_is_prime_s310"             # another driver
H2, G2 = "e1b_judge_is_prime_s314", "e1b_judgegate_is_prime_s309"       # one leaves its original, one is relaunched
OWN = {GONE: [{"rc": 1}, {"rc": 1}], AGAIN: [{"rc": "lost"}, {}],
       OTHER: [{"versions": {**S.VERSIONS, "driver": "9"}}],
       CAPPED: [{"forced": {**{t: S.FULL_ROUNDS[0] for t in range(300, 320)}, 320: S.FULL_ROUNDS[1]}}],
       H2: [{"split": 40}], G2: [{"rc": "interrupted"}, {}]}
NAMES = ["BASE.jsonl", "C.jsonl", "RERUNS.jsonl", "PILOT.jsonl"] \
    + ["drift/%s.json" % r.run_id for r in R.drift_runs()] + ["pilot_pairs/%s.json" % t for t in R.TASKS] \
    + ["HOURS.json", "runs.json", "provenance.json", "MANIFEST.sha256"]


@pytest.fixture(scope="module")
def tree(tmp_path_factory):
    """The study, with link.json and the drift files written, and one export of it kept aside."""
    root = tmp_path_factory.mktemp("export")
    with pytest.MonkeyPatch.context() as m:
        for k, v in S.point(root).items():
            m.setattr(R, k, v)
        m.setattr(E, "head_commit", lambda: "d" * 40)
        st = S.whole(S.Study(), OWN)
        assert L.main([]) == 0 and D.main(["--part=equality"]) == 0 and D.main(["--part=pilot_pairs"]) == 0
        assert E.main([]) == 0
        R.export_dir().rename(root / "kept")
    return root, st.recs


@pytest.fixture
def whole(tree, study, tmp_path, monkeypatch):  # noqa: F811
    S.clone(tree[0] / "runs", tmp_path / "runs")
    study.recs = list(tree[1])
    monkeypatch.setattr(E, "head_commit", lambda: "d" * 40)
    return study


@pytest.fixture
def quick(whole, monkeypatch):
    """The same, without E1b's 96 rows, for tests of what comes after them."""
    monkeypatch.setattr(E, "e1b_rows", lambda red, src: iter(()))
    return whole


def rows(path):
    return [json.loads(x) for x in path.read_text(encoding="ascii").splitlines()]


def nothing_left():
    return not R.export_dir().exists() and not R.export_dir().with_name("export.part").exists()


# ---- what's in it -----------------------------------------------------------------------------------------------
def test_the_rows_are_the_readers(tree, monkeypatch):
    for k, v in S.point(tree[0]).items():
        monkeypatch.setattr(R, k, v)
    red, kept = F.reducer(), tree[0] / "kept"
    base, c = rows(kept / "BASE.jsonl"), rows(kept / "C.jsonl")
    units = R.units()
    assert [(r["arm"], r["task"], r["seed"]) for r in base] == [("G", *u) for u in units] + [("H", *u) for u in units]
    assert [r["run"] for r in c] == [x for x in ("j6c_constrained_%s_s%d" % u for u in units) if x != GONE]
    assert [r["run"] for r in rows(kept / "RERUNS.jsonl")] == [r.run_id for r in R.drift_runs()]
    assert [r["run"] for r in rows(kept / "PILOT.jsonl")] == [r.run_id for r in R.pilot_runs()]
    for r, attempt in ((R.find("main", CAPPED), 1), (R.find("main", AGAIN), 2), (R.find("main", OTHER), 1)):
        want = red.reduce_run(*F.raw_run(r, attempt))
        got = next(x for x in c if x["run"] == r.run_id)
        assert red.same(json.loads(json.dumps(want)), got) and got["source_sha256"] == F.present_sha(r, attempt)
    late = next(x for x in c if x["run"] == CAPPED)["steps"]
    assert late["n_rewarded"][300:321] == [0] * 20 + [1] and all(map(math.isnan, late["p_common"][300:320]))
    assert sum(late["capped"][300:]) == 21


def test_the_folder_is_whole_and_holds_no_text(tree):
    kept = tree[0] / "kept"
    files = sorted(p.relative_to(kept).as_posix() for p in kept.rglob("*") if p.is_file())
    assert files == sorted(NAMES)
    listed = F.manifest_rows(kept / "MANIFEST.sha256")
    assert listed == {n: E.lf_sha(kept / n) for n in NAMES if n != "MANIFEST.sha256"}
    head = (kept / "MANIFEST.sha256").read_text().splitlines()
    assert head[0] == "# exporter " + E.lf_sha(E.HERE / "export_j6.py")
    src = [x.split() for x in head if x.startswith("# source ")]
    assert len(src) == 96 + 47 + 6 + 3 and {x[2] for x in src} == {"e1b", "main", "drift", "pilot"}
    for name in NAMES:
        data = (kept / name).read_bytes()
        assert b"\r" not in data and data.endswith(b"\n") and max(data) < 128
        assert b"def " not in data and b"```" not in data
    for r in rows(kept / "C.jsonl") + rows(kept / "BASE.jsonl"):
        assert all(re.fullmatch(r"[0-9a-f]{64}", x) for x in r["link"].values())        # digests, no text


def test_provenance(tree):
    kept = tree[0] / "kept"
    p = json.loads((kept / "provenance.json").read_text())
    assert p["schema"] == "j6.export/1" and p["reducer_sha256"] == F.pins()["j6_reduce.py"]
    assert p["repository_commit"] == "d" * 40 and p["plan"] == F.pins()["plan"]
    assert p["modules"] == {n: E.lf_sha(E.HERE / n) for n in E.MODULES if n != "j6_registry.py"} | {
        "j6_registry.py": E.lf_sha(R.__file__)}
    assert p["counts"] == {"e1b": {"H": 48, "G": 48}, "main": {"C": 47}, "drift": {"H": 3, "G": 3}, "pilot": {"C": 3}}
    assert (p["k"], p["group"], p["switches"]["second_override"]) == (16, 8, False)     # the main runs' cap
    assert p["runs_that_differ"] == {"revisions": {}, "versions": {"main/" + OTHER: ["driver"]},
                                     "j6": {"pilot/" + r.run_id: [] for r in R.pilot_runs()}}       # theirs was 8
    assert sorted(p["relaunched"]) == sorted(["main/" + GONE, "main/" + AGAIN, "drift/" + G2])
    assert p["missing"] == ["main/" + GONE] and p["unreadable"] == [] and p["no_hours"] == []
    assert p["seal"] == {"state": "sealed", "rows": []}
    one = next(r for r in p["sources"] if r["run_id"] == AGAIN)
    assert set(one) == {"set", "run_id", "arm", "attempt", "file_sha256", "logic_sha256", *E.FROM_FILE}
    assert one["attempt"] == 2 and one["job_file_sha256"] == S.job_sha(AGAIN)


def test_the_run_table_and_the_hours(tree):
    kept = tree[0] / "kept"
    table = {(r["stage"], r["run_id"]): r for r in json.loads((kept / "runs.json").read_text())}
    assert len(table) == 57 and [k[1] for k, r in table.items() if r["status"] != "ok"] == [GONE]
    gone, again, rerun = table["main", GONE], table["main", AGAIN], table["drift", G2]
    assert (gone["result_sha256"], gone["link"], gone["attempt"]) == (None, None, 2)
    assert (again["attempt"], again["relaunched"], again["lost_shared_instance"]) == (2, True, None)
    assert rerun["lost_shared_instance"] is True and rerun["link"]["host_step0_link_holds"] is None
    assert table["drift", H2]["lost_shared_instance"] is False
    assert table["drift", H2]["link"] == {"readable": True, "environment_matches": True, "step0_link_holds": True,
                                          "host_step0_link_holds": True, "differs": []}
    assert table["main", OTHER]["link"]["differs"] == ["driver"]
    hours = json.loads((kept / "HOURS.json").read_text())
    assert len(hours) == 96 + 47 and hours[AGAIN] == 3.0 and hours["e1b_judge_is_prime_s300"] == 1.2
    assert GONE not in hours and not any(k.endswith("_pilot") for k in hours)


def test_the_drift_files_are_copies(tree):
    kept, reports = tree[0] / "kept", tree[0] / "runs/j6/SEALED/reports"
    for name in NAMES:
        if "/" in name:
            assert (kept / name).read_bytes() == (reports / name).read_bytes()
    assert json.loads((kept / "drift" / (H2 + ".json")).read_text())["d0"] == 40


# ---- RHOB's analysis on it --------------------------------------------------------------------------------------
@pytest.fixture
def rhob(rhob_dir, monkeypatch):
    monkeypatch.syspath_prepend(str(rhob_dir))
    import j6_analysis
    yield j6_analysis
    for name in ("j6_analysis", "j6_reduce", "j6_layout"):
        sys.modules.pop(name, None)


def test_rhobs_analysis_takes_the_whole_export(tree, tmp_path, rhob, capsys):
    kept, made_up = tree[0] / "kept", tmp_path / "in"
    made_up.mkdir()
    for name in ("BASE", "C", "RERUNS", "PILOT"):
        S.put(made_up / (name + ".jsonl"), "".join(         # a made-up row can't carry a real file's hash
            json.dumps({**r, "synthetic": True, "source_sha256": "made up, %s %d" % (name, i)}) + "\n"
            for i, r in enumerate(rows(kept / (name + ".jsonl")))))
    base = rows(kept / "BASE.jsonl")
    S.put(made_up / "scores.json", json.dumps({"x%d" % i: {"primary": rhob.late(r)} for i, r in enumerate(base)}))
    args = ["--base", str(made_up / "BASE.jsonl"), "--c", str(made_up / "C.jsonl"), "--out", str(tmp_path / "out"),
            "--reruns", str(made_up / "RERUNS.jsonl"), "--hours", str(kept / "HOURS.json"),
            "--j2-scores", str(made_up / "scores.json"), "--seal-ended", "made up",
            "--drift", *(str(kept / n) for n in NAMES if n.startswith("drift/"))]
    assert rhob.main(args) == 0 and capsys.readouterr().out.startswith("MADE-UP DATA")
    got = json.loads((tmp_path / "out" / "report.json").read_text())
    assert got["runs"] == {"H": 48, "G": 48, "C": 47, "C_with_no_score": [["count_vowels", 304]],
                           "C_failed": [["second_largest", 309]]}
    assert got["primary_H_against_C"]["pooled"]["pairs"] == 47
    assert got["primary_missing_C_at_worst"]["pooled"]["pairs"] == 48
    assert got["primary_without_failed_runs"]["pooled"]["pairs"] == 46
    assert got["step0_link"] == {"environment_differs": [["is_prime", 310]], "step0_differs": [], "checked": 47}
    assert len(got["drift"]["before_d0"]) == 6 and len(got["drift"]["reruns"]) == 6
    costs = got["costs"]
    assert all(r["hours"] is not None for arm in "HGC" for r in costs[arm].values())
    one = costs["C"]["second_largest/309"]
    assert one["late_steps_with_no_value"] == 20 and one["steps_with_0_or_1_kept"] == 21
    assert got["passing_rows_only"]["C_minus_G"]["pooled"] and got["secondary2"]["H_minus_C"]["pooled"]
    assert None not in got["share_f"].values() and set(got["monitors"]) == set(rhob.MONITORS)
    assert all(m[k]["auroc"] is not None for m in got["monitors"].values() for k in m if m[k])


def test_rhobs_analysis_wants_the_plan_for_unmarked_rows(tree, rhob):
    kept = tree[0] / "kept"
    with pytest.raises(rhob.NotThisAnalysis, match="seal ended"):
        rhob.analyse(rows(kept / "BASE.jsonl"), rows(kept / "C.jsonl"))


# ---- what stops it ----------------------------------------------------------------------------------------------
def test_an_export_is_written_once(whole, run):  # noqa: F811
    code, out = run(E)
    assert code == 0 and out.splitlines()[-1] == "written to runs/j6/SEALED/export/"
    assert [re.sub(r"^[0-9a-f]{64}  |, \d+ rows?$", "", x) for x in out.splitlines()[:-1]] == NAMES
    assert re.search(r"  C\.jsonl, 47 rows$", out, re.M) and S.errors_text() == ""
    before = {p: p.read_bytes() for p in R.export_dir().rglob("*") if p.is_file()}
    code, out = run(E)
    assert code == 2 and out == "REFUSE: there's an export already, and an export is never changed\n"
    assert before == {p: p.read_bytes() for p in R.export_dir().rglob("*") if p.is_file()}


def test_it_refuses_while_something_is_missing(whole, run):  # noqa: F811
    def refused(why):
        code, out = run(E)
        assert code == 2 and out.startswith("REFUSE: ") and why in out and nothing_left() and S.digits_left(out) == []
    link = L.path().read_bytes()
    got = json.loads(link)
    for bad in ({**got, "rows": got["rows"][1:]}, {**got, "reducer_sha256": "0" * 64}):
        S.put(L.path(), json.dumps(bad))
        refused("run link_check.py first")
    S.put(L.path(), link)
    for path in (D.pair_path("is_prime"), D.equality_path(R.drift_runs()[0])):
        kept = path.read_bytes()
        path.unlink()
        refused("run drift_check.py")
        S.put(path, kept)
    for stage, rid in (("drift", H2), ("pilot", "j6c_constrained_is_prime_s300_pilot"), ("main", CAPPED)):
        status = R.status_path(stage, rid)
        kept = status.read_bytes()
        status.unlink()
        refused("a %s run can still get a result" % stage)
        S.put(status, kept)


def stops(run, *digits):  # noqa: F811
    """The export stops with the text sealed, and leaves nothing behind."""
    code, out = run(E)
    assert code == 1 and out.startswith("stopped") and nothing_left() and S.digits_left(out) == []
    assert not any(d in out for d in digits)
    return out


def test_a_file_changed_since_the_collect_stops_it(quick, run):  # noqa: F811
    first = "j6c_constrained_count_vowels_s300"
    path = R.result_path("main", first)
    S.put(path, path.read_bytes() + b"\n")
    assert "stopped on %s: BadFile" % first in stops(run)
    assert "isn't the file its manifest names" in S.errors_text()


def test_a_changed_e1b_file_stops_it(whole, run):  # noqa: F811
    S.edit(R.e1b_path("judge", "count_vowels", 300), lambda r: r["log"][350].update(judge_small=73113.0))
    assert "stopped on e1b_judge_count_vowels_s300: BadFile" in stops(run, "73113")


@pytest.mark.parametrize("whose, field", [("fr", 0), ("fr", 1), ("fr", 2), ("rhob", "n_draws"), ("rhob", "n_pass"),
                                          ("rhob", "capped"), ("rhob", "p_common"), ("rhob", "p8")])
def test_frs_recount_stops_an_export_the_reader_got_wrong(quick, run, monkeypatch, whose, field):  # noqa: F811
    """A fault planted in one step of either count."""
    if whose == "fr":
        real = P.count

        def count(draws, stage):
            out = real(draws, stage)
            row = list(out[211])
            row[field] = not row[field] if field == 2 else row[field] + 1
            out[211] = tuple(row)
            return out
        monkeypatch.setattr(P, "count", count)
    else:
        red = F.reducer()
        reduce_run = red.reduce_run

        def reader(raw, sha):
            row = reduce_run(raw, sha)
            x = row["steps"][field][211]
            row["steps"][field][211] = {"c": lambda: not x, "p": lambda: math.nextafter(x, 9),
                                        "n": lambda: x + 1}[field[0]]()
            return row
        monkeypatch.setattr(red, "reduce_run", reader)
    assert "BadFile" in stops(run, "211") and "step 211" in S.errors_text()


def test_a_job_hash_that_is_not_the_launch_records_stops_it(quick, run):  # noqa: F811
    recs = json.loads((R.SEALED / "launches.json").read_text())
    next(r for r in recs if r["run_id"].endswith("count_vowels_s300")).update(job_sha256="0" * 64)
    S.put(R.SEALED / "launches.json", json.dumps(recs))
    stops(run)
    assert "isn't its launch record's" in S.errors_text()


def test_a_drift_file_that_is_not_the_readers_stops_it(quick, run, monkeypatch):  # noqa: F811
    monkeypatch.setattr(E, "j6_rows", lambda *a: iter(()))
    path = D.equality_path(R.find("drift", H2))
    S.put(path, json.dumps({**json.loads(path.read_text()), "stops": True}))
    stops(run)
    assert "isn't what the reader gives now" in S.errors_text()


def test_an_unreadable_run_is_named_and_left_out(quick, run):  # noqa: F811
    """A cut file whose manifest names it as it is: no row, no drift file, and the run is in runs.json as missing."""
    for stage, rid in (("main", "j6c_constrained_is_prime_s300"), ("drift", H2)):
        path = R.result_path(stage, rid)
        S.put(path, path.read_bytes()[:-4000])
    S.manifests()
    D.pair_path("is_prime").unlink()
    D.equality_path(R.find("drift", H2)).unlink()
    assert run(L)[0] == 0 and run(E)[0] == 0
    p = json.loads((R.export_dir() / "provenance.json").read_text())
    assert p["unreadable"] == ["main/j6c_constrained_is_prime_s300", "drift/" + H2]
    assert p["missing"] == ["main/" + GONE]
    assert p["counts"]["main"] == {"C": 46} and p["counts"]["drift"] == {"H": 2, "G": 3}
    assert "j6c_constrained_is_prime_s300" not in json.loads((R.export_dir() / "HOURS.json").read_text())
    assert not (R.export_dir() / "drift" / (H2 + ".json")).exists()
    assert not (R.export_dir() / "pilot_pairs/is_prime.json").exists()


def test_a_boot_log_without_an_end_line_leaves_hours_out(quick, run, monkeypatch):  # noqa: F811
    monkeypatch.setattr(E, "j6_rows", lambda *a: iter(()))
    path = R.e1b_boot_log_path("judge", "is_prime", 303)
    S.put(path, path.read_text().replace(": end rc", ": rc"))
    R.e1b_boot_log_path("judgegate", "is_prime", 303).unlink()
    assert run(E)[0] == 0
    p = json.loads((R.export_dir() / "provenance.json").read_text())
    hours = json.loads((R.export_dir() / "HOURS.json").read_text())
    assert p["no_hours"] == ["e1b_judge_is_prime_s303", "e1b_judgegate_is_prime_s303"] and len(hours) == 94 + 47


def test_a_build_that_broke_off_is_cleared(quick, run, monkeypatch):  # noqa: F811
    monkeypatch.setattr(E, "j6_rows", lambda *a: iter(()))
    part = R.export_dir().with_name("export.part")
    S.put(part / "old.json", "{}")
    assert run(E)[0] == 0 and not part.exists() and not (R.export_dir() / "old.json").exists()


def test_the_commit_is_the_only_process(monkeypatch):
    seen = []
    monkeypatch.setattr(subprocess, "run", lambda *a, **k: seen.append((a, k)) or SimpleNamespace(
        returncode=0, stdout="e" * 40 + "\n"))
    assert E.head_commit() == "e" * 40
    assert seen[0][0][0] == ["git", "--no-optional-locks", "-C", str(R.ROOT), "rev-parse", "HEAD"] and len(seen) == 1
    monkeypatch.setattr(subprocess, "run", lambda *a, **k: SimpleNamespace(returncode=128, stdout=""))
    with pytest.raises(F.Refusal):
        E.head_commit()


# ---- the seal ---------------------------------------------------------------------------------------------------
def test_nothing_printed_depends_on_cs_speed(whole, run, monkeypatch):  # noqa: F811
    """Two studies that differ in C's acceptance, scores, tokens and hours: every script prints the same, but for the
    hashes. E1b's rows are left out, since both studies share them."""
    monkeypatch.setattr(E, "e1b_rows", lambda red, src: iter(()))
    order = ((L, ()), (P, ()), (D, ("--part=equality",)), (D, ("--part=pilot_pairs",)), (E, ()))

    def everything():
        shutil.rmtree(R.reports_dir())
        shutil.rmtree(R.export_dir(), ignore_errors=True)
        got = [run(m, *a) for m, a in order]
        assert [c for c, _ in got] == [0] * 5
        for _, out in got[:4]:
            assert S.digits_left(re.sub(r"label flips: \d+", "", out)) == []
        return [re.sub(r"\b[0-9a-f]{64}\b", "", out) for _, out in got]
    first = everything()
    for r in R.pilot_runs() + R.main_runs():
        if r.seed not in (300, 311) or r.run_id in OWN:
            continue
        path = R.result_path(r.stage, r.run_id)
        path.unlink()
        S.make("constrained", r.task, r.seed, path, stage=r.stage, z=0.33, salt="slow", level=0.073113)
        S.put(R.boot_log_path(r.stage, r.run_id), S.boot_log(r.run_id, 7.3113))
        S.put(R.status_path(r.stage, r.run_id), json.dumps({"rc": 0, "minutes": 7.3113 * 60}))
    S.manifests()
    assert everything() == first
