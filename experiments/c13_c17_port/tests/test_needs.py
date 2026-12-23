import sys; sys.dont_write_bytecode = True  # noqa: E401,E702  first statement: leave no __pycache__ anywhere
"""phaseb_needs.py: the task entries, the pins, the HEAD record and what --check-head refuses."""
import copy
import json
import re
import subprocess

import pytest
import run_tasks as RT

import phaseb_needs as N
from conftest import COMMIT, REPO, fake_git, rerecord, write


def test_the_entries_pass_the_runners_own_schema_and_order():
    tasks = N.task_entries()
    assert RT.validate_tasks(tasks) == []
    assert tuple(t["id"] for t in tasks) == ("cache", "c13", "c14", "c15", "c16", "c17") == N.TASK_IDS
    for t in tasks:
        assert t["cmd"] == ["python", "-B", N.START, t["id"]] and t["python"] == "3.13.14"
        assert t["with"][:2] == ["numpy==2.4.3", "scipy==1.17.1"]
        assert len(t["with"]) == (5 if t["id"] == "c15" else 2)
        assert t["outputs"][-1] == "%s/%s" % (N.TASK_OUT, t["id"])
        assert sorted(p for p in t["needs"] if p.startswith("paper/")) == sorted(
            "paper/analysis/%s.py" % n for n in ("_common", "detection_metrics", "grid_benchmark", "threshold_sweep"))
        assert len(set(t["needs"])) == len(t["needs"]) and "runs/e1b/audit" not in " ".join(t["needs"])


def test_the_versions_are_e1b_pins():
    pins = json.loads((REPO / N.PINS_JSON).read_text(encoding="utf-8"))
    assert N.PYTHON == pins["_env"]["python"]
    assert N.WITH == tuple("%s==%s" % (k, pins["_env"][k]) for k in ("numpy", "scipy"))


def test_every_need_is_on_disk_but_the_files_the_main_session_adds():
    """Names only: no run file is opened. The deviation entries and the committed record come last."""
    gone = set(N.missing(REPO)) - set(N.DEVIATIONS) - {N.C17_DEV_SHA, N.RECORD, N.NOTES}
    if any(p.startswith(("runs/", "paper/")) for p in gone):
        pytest.skip("a checkout without the private inputs")
    assert gone == set()


def test_missing_sees_absent_wrong_case_and_empty_inputs(tree):
    assert N.missing(tree) == []
    (tree / N.STORED[4]).unlink()
    (tree / N.C16 / "c16_reach.py").rename(tree / N.C16 / "C16_reach.py")
    (tree / "runs/fr1/screen/synthetic.json").unlink()
    want = [N.STORED[4], N.C16 + "/c16_reach.py", "runs/fr1/screen (an empty folder)"]
    assert sorted(N.missing(tree)) == sorted(want)
    assert "runs/fr1/screen (an empty folder)" not in N.missing(tree, ("c13",))


def test_the_frozen_texts_and_code_match_now():
    assert [b for b in N.frozen_problems(REPO)] == []


@pytest.mark.parametrize("rel, said", [
    (N.C15 + "/PRESPEC.md", "differs from its PRESPEC.sha256"), (N.C17 + "/c17_run.py", "is not the file its"),
    (N.C17 + "/DEVIATIONS.md", "first word is not the LF SHA-256")])
def test_frozen_problems_sees_one_byte(tree, rel, said):
    assert N.frozen_problems(tree) == []
    b = (tree / rel).read_bytes()
    write(tree / rel, b[:-2] + bytes([b[-2] ^ 1]) + b[-1:])
    got = N.frozen_problems(tree)
    assert len(got) == 1 and said in got[0]


def test_pin_rows(tree):
    assert N.pin_problems(tree) == []
    text = (tree / N.NOTES).read_text()
    write(tree / N.NOTES, text.replace("\n", "\r\n"))                      # CRLF reads as LF
    assert N.pin_problems(tree) == []
    write(tree / N.NOTES, text + text.splitlines()[0] + "\n")
    assert any("twice" in b for b in N.pin_problems(tree))
    write(tree / N.NOTES, "\n".join(text.splitlines()[1:]) + "\nADD x y z\n")
    got = N.pin_problems(tree)
    assert any("malformed" in b for b in got) and any("not exactly" in b for b in got)


def test_the_real_notes():
    """PORT_NOTES.md's rows equal the real files, and its timeouts and cost figures are the task entries'."""
    assert N.pin_problems(REPO) == []
    text = " ".join((REPO / N.NOTES).read_text(encoding="ascii").split())
    for t in N.TASK_IDS:
        assert re.search(r"\| %s \| [^|]+ \| [^|]+ \| %d min \|" % (t, N.TIMEOUT_MIN[t]), text), t
    backstop = 10 + sum(m + 3 for m in N.TIMEOUT_MIN.values()) + 2           # README.md of the runner, "Worst case"
    usd = (backstop + 5) / 60 * (0.357 + 100 * 0.08 / 720 + 0.005)
    assert "backstop %d min" % backstop in text and "USD %.4f" % usd in text and usd < 1.93
    assert "naming it and its limit, USD 1.93" in text and "The limit is USD 1.93 in all" in text


def test_launch_problems_is_empty_only_when_everything_holds(tree):
    git = fake_git(tree)
    assert N.launch_problems(tree, git) == []
    assert N.load_record(tree)["commit"] == COMMIT


def refused(tree, git, said):
    got = N.launch_problems(tree, git)
    assert any(said in b for b in got), got


def test_a_record_that_is_not_committed_or_differs_from_head_is_refused(tree):
    base = fake_git(tree)
    refused(tree, lambda r, *a: None if a == ("show", "HEAD:" + N.RECORD) else base(r, *a),
            "is not committed at HEAD")
    old = (tree / N.RECORD).read_bytes()
    write(tree / N.RECORD, old.replace(COMMIT.encode(), b"c" * 40))
    refused(tree, lambda r, *a: old if a == ("show", "HEAD:" + N.RECORD) else base(r, *a), "differs from its blob")


def test_a_stale_record_is_refused(tree):
    """A frozen file changed and committed after the record was made; one the record's commit doesn't hold; and a
    record whose commit isn't in HEAD's history."""
    rel, base = N.C13 + "/d1_advantage.py", fake_git(tree)
    refused(tree, lambda r, *a: b"other\n" if a == ("show", "HEAD:" + rel) else base(r, *a), "HEAD now holds another")
    refused(tree, lambda r, *a: b"other\n" if a == ("show", COMMIT + ":" + rel) else base(r, *a),
            "the commit it names holds another")
    refused(tree, lambda r, *a: None if a[0] == "merge-base" else base(r, *a), "not HEAD or an ancestor")


def test_a_later_commit_of_a_prespec_is_refused(tree):
    base = fake_git(tree)
    refused(tree, lambda r, *a: b"c" * 40 + b" 2026-12-20T00:00:00Z\n" if a[0] == "log" else base(r, *a),
            "answers for the frozen guards have changed")


def test_an_uncommitted_input_is_refused(tree):
    base = fake_git(tree)

    def git(r, *a):
        return None if a[0] == "show" and a[1].endswith(N.C14 + "/DEVIATIONS.md") else base(r, *a)
    N.write_record(tree, git)
    refused(tree, git, "HEAD holds no %s/DEVIATIONS.md" % N.C14)


def test_the_working_tree_must_equal_the_record(tree):
    git, rel = fake_git(tree), N.STORED[5]
    kept = {p: git(tree, "show", "HEAD:" + p) for p in (rel,)}

    def head(r, *a):
        p = a[1].partition(":")[2] if a[0] == "show" else None
        return kept[p] if p in kept else git(r, *a)
    write(tree / rel, b"changed\n")
    refused(tree, head, "%s differs from the record" % rel)
    write(tree / rel, kept[rel])
    write(tree / N.UNTRACKED[0], b"changed\n")                            # git can't see this one; the record can
    refused(tree, head, "%s differs from the record" % N.UNTRACKED[0])


def test_a_changed_or_added_run_file_is_refused(tree):
    """extract.py pins the run files of E1, E1b and FR-1 and only hashes June's and MARL's, so git has to vouch for
    every run path it holds."""
    base, asked = fake_git(tree), []

    def git(said):
        def g(r, *a):
            if a[0] in said:
                asked.append(a)
                return said[a[0]]
            return base(r, *a)
        return g
    refused(tree, git({"diff": b"runs/batch/x.jsonl\n"}), "runs/batch/x.jsonl differs from HEAD")
    refused(tree, git({"ls-files": b"runs/batch/new.jsonl\n"}), "runs/batch/new.jsonl is not in git")
    refused(tree, git({"diff": None}), "git could not compare the run files")
    named = {p for a in asked for p in a[a.index("--") + 1:]}
    assert named == {p for t in N.TASK_IDS for p in N.RUN_DATA[t]} - {"runs/e1b/main"}


def test_real_git_holds_the_run_paths():
    tracked = subprocess.run(["git", "-C", str(REPO), "ls-files", "--", *N.RUN_TRACKED], capture_output=True,
                             text=True, stdin=subprocess.DEVNULL).stdout.split()
    if not tracked:
        pytest.skip("a checkout without the history")
    assert all(any(f == p or f.startswith(p + "/") for f in tracked) for p in N.RUN_TRACKED)
    assert N.run_data_problems(REPO) == []


def test_a_stale_task_list_is_refused(tree):
    git = fake_git(tree)
    old = json.loads((tree / N.TASK_LIST).read_text(encoding="ascii"))
    old[3]["timeout_min"] = 40
    write(tree / N.TASK_LIST, json.dumps(old))
    refused(tree, git, "launch_tasks.json is not the output of phaseb_needs.py --tasks")


def test_a_launch_commit_the_record_does_not_hold_is_refused(tree):
    assert N.launch_commit_problems(tree) == []
    write(tree / N.LAUNCHES, json.dumps([{"stage": "main", "git_commit": "d" * 40}]))
    refused(tree, fake_git(tree), "whose scripts/e1b_job.py the record does not hold")
    write(tree / N.LAUNCHES, json.dumps([{"stage": "main"}]))
    assert N.launch_commit_problems(tree)
    write(tree / N.LAUNCHES, "{")
    assert "unreadable" in N.launch_commit_problems(tree)[0]


def test_record_problems_names_each_gap(tree):
    good = N.load_record(tree)
    assert N.record_problems(good) == []
    for edit in (lambda r: r.update(format="x"), lambda r: r.update(commit="abc"),
                 lambda r: r["log"].pop(N.PRESPECS[3]), lambda r: r["show"].pop(),
                 lambda r: r["blobs"].pop(N.START), lambda r: r["blobs"].update({N.START: None}),
                 lambda r: r["untracked"].update({N.UNTRACKED[1]: None})):
        r = copy.deepcopy(good)
        edit(r)
        assert N.record_problems(r), edit
    assert N.record_problems([]) and N.record_problems({"format": N.RECORD_FORMAT})


def test_make_record_stops_when_the_tree_is_not_the_blob_the_guards_need(tree):
    base = fake_git(tree)
    with pytest.raises(SystemExit, match="is not the LF bytes"):
        N.make_record(tree, lambda r, *a: b"x" if a[0] == "show" and a[1].endswith(":" + N.JOB) else base(r, *a))
    with pytest.raises(SystemExit, match="names no commit"):
        N.make_record(tree, lambda r, *a: b"" if a[0] == "log" else base(r, *a))


def test_real_git_answers_for_the_guards():
    """The 12 pre-spec paths and the trace's three blobs, with the repository's own git (read-only log and show)."""
    if subprocess.run(["git", "-C", str(REPO), "cat-file", "-e", N.TRACE_BLOBS[0][0]],
                      capture_output=True).returncode:
        pytest.skip("a checkout without the history")
    log, show = N._guard_answers(REPO, N._git)
    assert set(log) == set(N.PRESPECS) and len(show) == 15
    assert all(re.fullmatch(r"2026-12-1[89]T\S+", e["committed"]) for e in log.values())
    for commit, p in N.TRACE_BLOBS:
        assert [e["commit"] for e in show if e["path"] == p and e["commit"] == commit] == [commit]


def test_the_trace_blobs_are_the_ones_c13_names():
    text = (REPO / N.C13 / "PRESPEC.md").read_text(encoding="utf-8")
    code = (REPO / N.C13 / "d3_trace.py").read_text(encoding="utf-8")
    main, pilot, e1 = (c[:7] for c, _p in N.TRACE_BLOBS)
    assert "The 96 main launches ran commit %s, the 6 pilot launches %s." % (main, pilot) in text
    assert 'E1_FREEZE = "%s"' % e1 in code and 'JOB = "%s"' % N.JOB in code and 'E1_JOB = "%s"' % N.E1_JOB in code


def test_check_head_as_a_real_process(tree):
    """The launcher starts this script: in a folder with no git history it must exit 1, never 0."""
    r = subprocess.run([sys.executable, "-B", str(tree / N.NEEDS_PY), "--check-head"], capture_output=True, text=True,
                       cwd=str(tree))
    assert r.returncode == 1 and "is not committed at HEAD" in r.stdout, r.stdout + r.stderr
    (tree / N.TASK).unlink()
    r = subprocess.run([sys.executable, "-B", str(tree / N.NEEDS_PY), "--check-head"], capture_output=True, text=True,
                       cwd=str(tree))
    assert r.returncode == 1 and "%s is missing" % N.TASK in r.stdout


def test_the_record_holds_no_local_path(tree):
    text = json.dumps(rerecord(tree))
    assert str(tree) not in text and "Users" not in text and "\\\\" not in text
