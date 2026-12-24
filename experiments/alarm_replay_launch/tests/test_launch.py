"""What has to be true before a launch, and the launch's own limits. No AWS call is made."""
import ast, json, shutil, sys  # noqa: E401

import pytest

import alarm_needs as N
import launch_alarm_aws as A
from conftest import REPO

ENTRY = "# Log\n\n## 2026-12-25: one later use, by the alarm replay\n\nexperiments/alarm_replay reads the runs once.\n"
INSTRUCTION = A.WORDS
YES = {d: INSTRUCTION + '; 2026-12-25 "Yes, launch it", to "Launch the alarm test on %s, once, at most USD 0.38?"' % w
       for d, w in (("replication", "the replication's runs"), ("j5", "J5's runs"))}


def pinned():
    with pytest.MonkeyPatch.context() as c:
        c.setattr(N, "replication", lambda root: ({}, []))
        return N.tasks("replication")[0]["with"]


@pytest.fixture
def ready(small, tmp_path):
    """A made-up study with nothing in the way: the list written, and git holding the result and the log entry."""
    root = tmp_path / "r"
    shutil.copytree(small, root)
    (root / N.list_file("replication")).write_text(json.dumps(N.tasks("replication", root)), encoding="ascii")
    held = {"HEAD:" + p.relative_to(root).as_posix(): p.read_bytes() for p in N.primary_files(root)}
    held["HEAD:%s/DEVIATIONS.md" % N.REPL] = ENTRY.encode()
    return root, held, lambda: N.problems("replication", root, lambda repo, _show, ref: held.get(ref))


def test_nothing_stands_in_the_way_of_a_ready_study(ready):
    assert ready[2]() == []


def test_the_list_holds_the_used_runs_and_nothing_else_of_the_study(ready):
    root, _, _ = ready
    needs = N.tasks("replication", root)[0]["needs"]
    (root / "runs/e1b_repl/main/e1brep_judge_is_prime_s1348_extra.json").write_text("{}")
    assert N.tasks("replication", root)[0]["needs"] == needs
    assert sum(n.startswith("runs/") and n.endswith(".json") for n in needs) == 24 and len(needs) == len(set(needs))


def change(root, held, how):
    first = N.primary_files(root)[0]
    o = json.loads(first.read_text())
    if how == "no result":
        first.unlink()
    elif how in ("sealed", "counts only"):
        o["primary"] = {"control": "fails", "sealed_path": "x"} if how == "sealed" else None
        first.write_text(json.dumps(o))
    elif how == "result not committed":
        held.pop("HEAD:" + first.relative_to(root).as_posix())
    elif how == "no entry":
        held["HEAD:%s/DEVIATIONS.md" % N.REPL] = b"# Log\n"
    elif how == "draft entry":
        held["HEAD:%s/DEVIATIONS.md" % N.REPL] = (ENTRY + "The words: NOT GIVEN YET.\n").encode()
    elif how == "undated entry":
        held["HEAD:%s/DEVIATIONS.md" % N.REPL] = ENTRY.replace("2026-12-25", "SOON").encode()
    elif how == "a run changed":
        f = root / "runs/e1b_repl/main/e1brep_judge_is_prime_s1300.json"
        f.write_bytes(f.read_bytes() + b" ")
    elif how == "a run missing":
        (root / "runs/e1b_repl/main/e1brep_judge_is_prime_s1300.json").unlink()
    elif how == "a manifest changed":
        f = root / "runs/e1b_repl/main/MANIFEST.sha256"
        f.write_bytes(f.read_bytes() + b"\n")
    elif how == "an old list":
        (root / N.list_file("replication")).write_text("[]")
    elif how == "scored before":
        (root / "experiments/alarm_replay/out/replication").mkdir(parents=True)
    elif how == "a locked file changed":
        (root / "experiments/alarm_replay/replay.py").write_text("x")


@pytest.mark.parametrize("how, says", [
    ("no result", "NOT YET"), ("sealed", "NOTHING TO SCORE"), ("counts only", "NOTHING TO SCORE"), ("result not committed", "isn't committed"),
    ("no entry", "no finished, dated entry"), ("draft entry", "no finished, dated entry"), ("undated entry", "no finished, dated entry"),
    ("a run changed", "isn't the file its study lists"), ("a run missing", "isn't on this computer"), ("a manifest changed", "manifests"),
    ("an old list", "isn't what --tasks writes now"), ("scored before", "scored once"), ("a locked file changed", "isn't the locked file")])
def test_each_condition_stops_it(ready, how, says):
    root, held, problems = ready
    change(root, held, how)
    assert says in " ".join(problems())


def test_j5_waits_for_its_own_log_and_opens_nothing_before(j5, tmp_path, monkeypatch):
    root = tmp_path / "r"
    shutil.copytree(j5, root)
    (root / N.list_file("j5")).write_text(json.dumps(N.tasks("j5", root)), encoding="ascii")
    held = {}
    check = lambda: N.problems("j5", root, lambda repo, _show, ref: held.get(ref) if repo == "joint" else None, "joint")
    with monkeypatch.context() as c:
        c.setattr(N, "j5", lambda root: pytest.fail("J5 was opened"))
        assert "no finished, dated entry" in " ".join(check())
    held["origin/main:" + N.JOINT_LOG] = ENTRY.encode()
    assert check() == []
    f = next((root / "runs/j5/main").glob("*.json"))
    f.write_bytes(f.read_bytes() + b" ")
    assert "isn't the file its study lists" in " ".join(check())


def test_an_entry_can_be_a_bullet_as_in_j5s_log():
    log = "# Log\n\n## After stage 6\n\n- **One more use** (2026-12-25). experiments/alarm_replay reads the runs once.\n- **Other.** x\n"
    assert N.entry_problem(log.encode(), "x") is None
    assert N.entry_problem(log.replace(" (2026-12-25)", "").encode() + b"- **Later** (2026-12-26). y\n", "x")


@pytest.mark.parametrize("start", [lambda: N.main(["--tasks", "j5"]), lambda: A.main(["j5", "--plan"]),
                                   lambda: A.main(["j5", "--dry-run", "--allow-root"]), lambda: A.main(["j5", "--submit", "--allow-root"])])
def test_nothing_of_j5s_is_opened_before_its_entry(monkeypatch, start):
    monkeypatch.setattr(N, "j5_entry_problem", lambda *a: "no entry yet")
    monkeypatch.setattr(N, "j5", lambda root: pytest.fail("J5 was opened"))
    monkeypatch.setattr(A, "load_runner", lambda dataset: pytest.fail("the launcher was started"))
    with pytest.raises(SystemExit, match="REFUSED: no entry yet"):
        start()


def test_the_machine_gets_every_package_the_programs_import():
    names = set()
    for f in [N.FOLDER + "/alarm_task.py", N.T.EVENT] + [N.T.REPLAY + "/" + p for p in ("reduce_runs.py", "check_inputs.py", "replay.py", "check_replay.py")]:
        for node in ast.walk(ast.parse((REPO / f).read_text(encoding="utf-8"))):
            names |= {a.name for a in node.names} if isinstance(node, ast.Import) else {node.module} if isinstance(node, ast.ImportFrom) else set()
    outside = {n.split(".")[0] for n in names} - set(sys.stdlib_module_names) - {"sustained_drop_v2"}
    pins = {p.split("==")[0]: p.split("==")[1] for p in pinned()}
    assert outside == {"numpy", "scipy"} == set(pins)
    assert all(__import__(n).__version__ == v for n, v in pins.items())


def limits(monkeypatch, dataset, words, usd=A.USD):
    m, name = A.load_runner(dataset), A.NAME[dataset]
    doc = {"launches": {name: {"usd": usd, "words": words}}, "caller_root_" + dataset: {"words": words}}
    monkeypatch.setattr(m, "approvals_at_head", lambda: (doc, None))
    for f in ("head_problem", "live_launch_dirs"):
        monkeypatch.setattr(m, f, lambda *a: None)
    for f in ("task_list_problems", "head_check_problems"):
        monkeypatch.setattr(m, f, lambda *a: [])
    monkeypatch.setattr(m, "_run", lambda *a, **k: pytest.fail("an AWS call"))
    entry = [{"id": "alarm", "timeout_min": N.MINUTES}]
    return m, entry, m.local_problems(name, entry, True)


@pytest.mark.parametrize("dataset", ["replication", "j5"])
def test_only_a_yes_that_names_this_launch_and_its_cost_counts(monkeypatch, dataset):
    other = "j5" if dataset == "replication" else "replication"
    m, entry, bad = limits(monkeypatch, dataset, YES[dataset])
    assert bad == []
    wc = m.worst_case(entry)["usd"]
    assert wc < 0.19 and m.cost_problems(A.NAME[dataset], entry, wc) == [] and m.cost_problems(A.NAME[dataset], entry, 2 * wc)
    assert limits(monkeypatch, dataset, YES[dataset], usd=5.0)[2]
    for words in ("", INSTRUCTION, INSTRUCTION + '; 2026-12-24 "Yes, build it", to "Should I build the alarm test\'s AWS launch now, without launching it?"',
                  YES[other], YES[dataset].replace("0.38", "3"), YES[dataset].replace("2026-12-25", "2026-12-23")):
        assert limits(monkeypatch, dataset, words)[2]


@pytest.mark.parametrize("dataset", ["replication", "j5"])
def test_its_records_storage_tags_and_checks_are_its_own(dataset):
    m, name = A.load_runner(dataset), A.NAME[dataset]
    run = name + "_20261225T0600Z"
    assert m.launch_key(run) == "e1/cpu_alarm/%s/%s" % (dataset, run) and m.RUNS_DIR == REPO / "runs/cpu_alarm" / dataset
    with pytest.raises(ValueError):
        m.launch_key("rel1_20261223T2158Z")
    tags = {t["Key"]: t["Value"] for t in m.run_spec(run, {"id": "ami-x", "root_device": "/dev/xvda"}, "s", "t")["TagSpecifications"][0]["Tags"]}
    assert tags["Name"] == "fr-cpu-" + run and tags["Project"] == "flight-recorder-cpu-alarm"
    ud = m.render(run, 35, "0" * 64, "1" * 64)
    assert "e1/cpu_alarm/%s/%s" % (dataset, run) in ud and "e1/cpu/" not in ud and len(ud) < m.USER_DATA_MAX
    assert m.HEAD_CHECKS[name] == ((N.FOLDER + "/alarm_needs.py", "--check", dataset),)
    assert {"experiments/alarm_replay/replay.py", "experiments/alarm_replay/FILES.sha256", N.T.EVENT} <= set(m.ALSO_AT_HEAD[name])


def test_the_approvals_file_holds_no_yes_that_isnt_one():
    doc = json.loads((REPO / N.FOLDER / "approvals.json").read_text(encoding="ascii"))
    for dataset, name in A.NAME.items():
        assert doc["launches"][name]["usd"] == A.USD
        for w in (doc["launches"][name]["words"], doc["caller_root_" + dataset]["words"]):
            assert w == "" or (all(x in w for x in A.NAMED[dataset]) and A.NOT_A_YES not in w)


def test_the_locked_folder_is_as_it_was_locked():
    assert N.T.locked_problems(REPO) == []
