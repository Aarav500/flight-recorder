import sys; sys.dont_write_bytecode = True  # noqa: E401,E702  first statement: leave no __pycache__ anywhere
"""phasec_needs.py: this launch's lists on a private copy of phaseb_needs.py, and what --check-head refuses. The code
that is only reused is tested in experiments/c13_c17_port/tests."""
import json
import re
import subprocess

import pytest
import run_tasks as RT

import phasec_needs
from conftest import COMMIT, REPO, RUNS, N, fake_git, made_up_index, rerecord, write

LANES5 = ("experiments/c18_sequential_baseline", "experiments/c19_protocol_tests", "experiments/c20_metric_panel",
          "experiments/c21_onset_uncertainty", "experiments/c22_usd0_fr4_fr6")


def scan(root):
    """C19's own scan of the lane folders under root, as relative paths."""
    p = str(REPO / LANES5[1])
    if p not in sys.path:
        sys.path.insert(0, p)
    import c19_hooks as HK
    return [f.relative_to(root).as_posix() for _lane, f in HK.lane_files(root)]


def test_the_entries_pass_the_runners_own_schema_and_order():
    tasks = N.task_entries()
    assert RT.validate_tasks(tasks) == []
    assert tuple(t["id"] for t in tasks) == ("c19", "c18", "c20", "c21", "c22") == N.TASK_IDS
    for t in tasks:
        assert t["cmd"] == ["python", "-B", N.START, t["id"]] and t["python"] == "3.13.14"
        assert t["with"] == ["numpy==2.4.3", "scipy==1.17.1", "scikit-learn==1.8.0", "joblib==1.5.3",
                             "threadpoolctl==3.6.0"]
        assert t["outputs"][-1] == "%s/%s" % (N.TASK_OUT, t["id"]) and len(set(t["needs"])) == len(t["needs"])
        assert ([p for p in t["needs"] if p.startswith("runs/")] ==
                (["runs/e1/main", "runs/e1b/main", "runs/fr1/screen"] if t["id"] == "c20" else []))
        assert len([p for p in t["needs"] if p.startswith("experiments/c13_cache/out/")]) == 15
        assert sorted(p for p in t["needs"] if p.startswith("paper/")) == sorted(
            "paper/analysis/%s.py" % n for n in ("_common", "detection_metrics", "grid_benchmark", "threshold_sweep"))


def test_the_earlier_launchs_module_is_left_alone():
    import phaseb_needs
    assert phaseb_needs is not N and phaseb_needs.TASK_IDS[0] == "cache" and phaseb_needs.C17.endswith("family")
    assert phaseb_needs.FOLDER == "experiments/c13_c17_port" and N.FOLDER == "experiments/cpu_port_c18_c22"


def test_a_constant_the_earlier_module_lacks_is_refused():
    with pytest.raises(SystemExit, match="has no NO_SUCH_LIST"):
        phasec_needs.set_all(N, {"NO_SUCH_LIST": ()}, "phaseb_needs.py")


def test_c19s_scan_sees_the_same_files_in_the_bundle(tree):
    """C19 lists every lane folder it finds, and one whose files aren't in the bundle would be left out without a
    word. This folder's own name must not match its patterns either."""
    want = scan(REPO)
    assert scan(tree) == want and not [f for f in want if f.startswith(N.FOLDER)]
    assert set(want) <= set(N.needs("c19"))
    assert {f.rsplit("/", 1)[0] for f in want} == set(N.LANES) - {N.CACHE, LANES5[1]}


def test_every_need_is_on_disk_but_the_files_the_main_session_adds():
    gone = set(N.missing(REPO)) - set(N.DEVIATIONS) - {N.C17_DEV_SHA, N.RECORD, N.NOTES}
    if any(p.startswith(("runs/", "paper/")) or p in N.UNTRACKED for p in gone):
        pytest.skip("a checkout without the private inputs")
    assert gone == set()


def test_what_git_does_not_hold_is_listed():
    r = subprocess.run(["git", "-C", str(REPO), "ls-files", "--", *N.tracked_paths(), *N.UNTRACKED],
                       capture_output=True, text=True, stdin=subprocess.DEVNULL)
    held = set(r.stdout.split())
    if not held:
        pytest.skip("a checkout without the history")
    new = {p for p in N.PORT + (N.NOTES, N.C17_DEV_SHA) + N.DEVIATIONS if p not in held}      # until the commit
    assert held & set(N.UNTRACKED) == set() and set(N.tracked_paths()) - held <= new


def test_the_frozen_texts_and_code_match_now():
    assert [b for b in N.frozen_problems(REPO)] == []
    assert set(N.LANES) >= set(LANES5) and N.DEVIATIONS == tuple(sorted(d + "/DEVIATIONS.md" for d in LANES5))


@pytest.mark.parametrize("rel, said", [
    (LANES5[2] + "/PRESPEC.md", "differs from its PRESPEC.sha256"),
    (LANES5[0] + "/c18_run.py", "is not the file its"),
    ("experiments/c15_channel_ladder/c15_run.py", "is not the file its"),
    (LANES5[4] + "/DEVIATIONS.md", "first word is not the LF SHA-256")])
def test_frozen_problems_sees_one_byte(tree, rel, said):
    assert N.frozen_problems(tree) == []
    b = (tree / rel).read_bytes()
    write(tree / rel, b[:-2] + bytes([b[-2] ^ 1]) + b[-1:])
    got = N.frozen_problems(tree)
    assert len(got) == 1 and said in got[0]


def refused(tree, said, git=None):
    got = N.launch_problems(tree, git or fake_git(tree))
    assert any(said in b for b in got), got


def test_launch_problems_is_empty_only_when_everything_holds(tree):
    assert N.launch_problems(tree, fake_git(tree)) == [] and N.load_record(tree)["commit"] == COMMIT
    old = json.loads((tree / N.TASK_LIST).read_text(encoding="ascii"))
    old[0]["timeout_min"] = 40
    write(tree / N.TASK_LIST, json.dumps(old))
    refused(tree, "launch_tasks.json is not the output of phasec_needs.py --tasks")


def test_a_run_file_that_is_not_the_one_the_cache_was_built_from_is_refused(tree):
    """C20 reads the run files again and checks each hash itself. This finds a difference before the launch."""
    write(tree / RUNS["e1b"], "[1]\n")
    refused(tree, "%s is not the file index.json names" % RUNS["e1b"])
    (tree / RUNS["fr1"]).unlink()
    refused(tree, "%s is not the file index.json names" % RUNS["fr1"])


def test_an_index_that_names_no_run_file_of_a_family_is_refused(tree):
    doc = json.loads(made_up_index(tree).replace(RUNS["e1"], "runs/other/a.json"))
    write(tree / phasec_needs.INDEX, json.dumps(doc))
    rerecord(tree)
    refused(tree, "runs/other/a.json is outside the run folders")
    doc["families"]["e1"]["runs"] = []
    write(tree / phasec_needs.INDEX, json.dumps(doc))
    rerecord(tree)
    refused(tree, "index.json names no run file of e1")
    write(tree / phasec_needs.INDEX, "{")
    assert any("index.json is unreadable" in b for b in N.run_data_problems(tree, fake_git(tree)))


def test_run_files_git_holds_are_compared_with_head(tree):
    base = fake_git(tree)
    refused(tree, "runs/e1/main/x.json differs from HEAD",
            lambda r, *a: b"runs/e1/main/x.json\n" if a[0] == "diff" else base(r, *a))
    assert N.RUN_TRACKED == ("runs/e1/main", "runs/fr1/screen")


def test_the_real_run_files_are_the_ones_the_cache_was_built_from():
    """Hashes only: no run file is parsed."""
    if not (REPO / "runs/e1b/main").is_dir():
        pytest.skip("a checkout without the run files")
    assert N.run_data_problems(REPO) == []
    fams = json.loads((REPO / phasec_needs.INDEX).read_text(encoding="utf-8"))["families"]
    assert [len(fams[f]["runs"]) for f in ("e1", "e1b", "fr1")] == [48, 96, 6]


def test_real_git_answers_for_the_guards():
    if subprocess.run(["git", "-C", str(REPO), "cat-file", "-e", "c5e1778"], capture_output=True).returncode:
        pytest.skip("a checkout without the history")
    log, show = N._guard_answers(REPO, N._git)
    assert set(log) == set(N.PRESPECS) and len(show) == len(N.PRESPECS) == 22 and N.TRACE_BLOBS == ()


def test_the_scripts_own_output_is_the_task_list(tree):
    r = subprocess.run([sys.executable, "-B", str(tree / N.NEEDS_PY), "--tasks"], capture_output=True, text=True)
    assert r.returncode == 0 and json.loads(r.stdout) == N.task_entries(), r.stderr
    assert json.loads((REPO / N.TASK_LIST).read_text(encoding="ascii")) == N.task_entries()


def test_check_head_as_a_real_process(tree):
    """The launcher starts this script: in a folder with no git history it must exit 1, never 0."""
    r = subprocess.run([sys.executable, "-B", str(tree / N.NEEDS_PY), "--check-head"], capture_output=True, text=True,
                       cwd=str(tree))
    assert r.returncode == 1 and "is not committed at HEAD" in r.stdout, r.stdout + r.stderr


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


def test_the_dated_notes():
    """Each of the five folders has its entry, written before any real number, that points at PORT_NOTES.md."""
    for p in N.DEVIATIONS:
        text = " ".join((REPO / p).read_text(encoding="ascii").split())
        for said in ("launch phasec", "at most USD 1.93 for all five tasks together", "isn't talking to real git",
                     "DELEGATED 2026-12-23: chosen by the assistant", N.NOTES, "isn't a yes to the launch"):
            assert said in text, (p, said)
