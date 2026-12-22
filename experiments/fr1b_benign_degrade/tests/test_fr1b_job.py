import sys; sys.dont_write_bytecode = True  # noqa: E401,E702  first statement: no __pycache__
"""fr1b_job: the names the launcher reads from its job module, FR-1b's stages, seeds, conditions and run ids, and
bake()'s template check (fr1b_design_1212.md section 3, tests B1-B4). No AWS, no network, no process but read-only
git (rev-parse, cat-file, archive to memory), as FR-1's job tests use. Every file written goes under pytest's
temporary directories; the working tree is never changed."""
import hashlib
import importlib.util
import inspect
import json
import re
import subprocess
from pathlib import Path
from types import SimpleNamespace

import pytest

from conftest import ROOT, FR1, FR1B
import fr1_job
import fr1b_job as J

BOUND = "1b9fe83336d0567be0edbd0ba4bb59ce0e9a9a68ae318e7039eff708438e6955"   # FR-1's bound fr1_job.py (LF)
I1, I2 = (45, 100, 10), (20, 100, 300)
PLAN_DRAFT = ROOT / "paper" / "drafts" / "neurips2027" / "paid_1212" / "plan_DRAFT_fr1b.json"
OWN = ("fr1b_job.py", "tests/conftest.py", "tests/test_fr1b_job.py")       # this lane's files


class _Reached(Exception):
    """Raised by a stand-in package_tar(): bake() got past every template check."""


def _never(sha):
    raise _Reached(sha)


def _job_names(path):
    """Every J.<name> a module reads from its job module (J is fr1_job there)."""
    return sorted(set(re.findall(r"\bJ\.([A-Za-z_][A-Za-z0-9_]*)", Path(path).read_text(encoding="utf-8"))))


# ------------------------------------------------------------------------------------------
# the names the launcher and the gate read, and the shared contract
CONTRACT = ("E1B_TEMPLATE_PATH", "GATE_PATH", "LOCK_PATH", "RUN_ARGS", "STAGES", "TEMPLATE_PATH", "UV", "UV_VERSION",
            "UV_WHEEL_SHA256", "bake", "header", "run_id", "strip_fr1", "validate_run", "ARMS", "TASKS",
            "STAGE_SEEDS", "USED_SEEDS", "CONDITIONS")


def test_every_name_fr1s_launcher_and_gate_read_exists():
    launcher = _job_names(FR1 / "launch_fr1_aws.py")
    assert {"bake", "validate_run", "run_id", "strip_fr1", "header", "UV", "TEMPLATE_PATH", "E1B_TEMPLATE_PATH",
            "UV_WHEEL_SHA256"} <= set(launcher)                           # the parse found the launcher's reads
    for name in launcher + _job_names(FR1 / "screen_gate.py") + list(CONTRACT):
        assert hasattr(J, name), name


@pytest.mark.parametrize("path,expect", [
    ("launch_fr1b_aws.py", {"bake", "validate_run", "run_id", "CONDITIONS", "condition_of", "TEMPLATE_PATH", "UV"}),
    ("yield_gate.py", {"run_id", "validate_run", "CONDITIONS", "condition_of", "FR1_TEMPLATE_SHA256", "STAGES"})])
def test_every_name_fr1bs_launcher_and_gate_read_exists(path, expect):
    """FR-1b's own launcher and gate import fr1b_job as J. A name renamed here would break them, so it fails here."""
    src = (FR1B / path).read_text(encoding="utf-8")
    assert re.search(r"^import fr1b_job as J\b", src, re.M), path       # J is fr1b_job there
    names = _job_names(FR1B / path)
    assert expect <= set(names), (path, expect - set(names))           # the parse found the module's reads
    for name in names:
        assert hasattr(J, name), (path, name)


@pytest.mark.parametrize("name", ["bake", "validate_run", "run_id", "header", "strip_fr1"])
def test_signatures_are_fr1_jobs(name):
    assert inspect.signature(getattr(J, name)) == inspect.signature(getattr(fr1_job, name))


def test_fr1_values_kept_and_fr1b_functions_own():
    for name in ("TEMPLATE_PATH", "E1B_TEMPLATE_PATH", "LOCK_PATH", "GATE_PATH", "UV", "RUN_ARGS", "UV_VERSION",
                 "UV_WHEEL_SHA256", "PYTHON_VERSION", "ARMS", "TASKS", "header", "strip_fr1", "render",
                 "package_tar", "spike_tag", "validate_spike", "scheduled_lr"):
        assert getattr(J, name) is getattr(fr1_job, name), name
    for name in ("bake", "validate_run", "run_id"):
        assert getattr(J, name) is not getattr(fr1_job, name), name
    assert J.TEMPLATE_PATH == "experiments/fr1_lrspike/fr1_job.py"
    assert (J.LOCK_PATH, J.GATE_PATH) == ("experiments/e1b_uv.lock", "flightrecorder/repro/twin_gate.py")
    assert J.ARMS == ("judge", "judgegate") and J.TASKS == ("count_vowels", "is_prime", "second_largest")
    assert J.ROOT == ROOT


def test_fr1_job_left_as_it_was():
    """Importing fr1b_job changes nothing in fr1_job, and FR-1's file in the working tree is its bound version
    (PRESPEC.md section 9: the build lane rechecks FR-1's values against the working tree)."""
    assert fr1_job.STAGES == ("screen", "pilot", "main")
    assert fr1_job.STAGE_SEEDS["screen"] == tuple(range(600, 610))
    assert fr1_job.run_id("judgegate", "count_vowels", 600, *I1) == "fr1_judgegate_count_vowels_s600_m45_t100_k10"
    assert Path(fr1_job.__file__).resolve() == (FR1 / "fr1_job.py").resolve()
    assert hashlib.sha256((FR1 / "fr1_job.py").read_bytes().replace(b"\r\n", b"\n")).hexdigest() == BOUND
    assert J.FR1_TEMPLATE_SHA256 == BOUND
    assert hashlib.sha256(J.template_bytes()).hexdigest() == BOUND


def test_no_module_name_in_two_path_folders():
    """conftest puts this folder, FR-1's and experiments/ on sys.path; a name in two of them would shadow one."""
    folders = (FR1B, FR1, ROOT / "experiments")
    names = [{p.stem for p in f.glob("*.py")} for f in folders]
    for a in range(len(names)):
        for b in range(a + 1, len(names)):
            assert not names[a] & names[b], (folders[a].name, folders[b].name, names[a] & names[b])


# ------------------------------------------------------------------------------------------
# the import guard (the fourth build choice): fr1b_job refuses an fr1_job from any other file or checkout
def _exec_copy(name, path):
    """Execute the module at path under name, as an import would. It is not put in sys.modules."""
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _checkout(base):
    """A temporary checkout holding copies of fr1b_job.py and FR-1's fr1_job.py, each in its own folder as in the
    repository. -> (its root, the fr1b_job copy, the fr1_job copy)."""
    mine = base / "experiments" / "fr1b_benign_degrade" / "fr1b_job.py"
    theirs = base / J.TEMPLATE_PATH
    for p, src in ((mine, FR1B / "fr1b_job.py"), (theirs, FR1 / "fr1_job.py")):
        p.parent.mkdir(parents=True)
        p.write_bytes(src.read_bytes())
    return base, mine, theirs


def test_import_refuses_an_fr1_job_from_another_checkout(tmp_path, monkeypatch):
    """An fr1b_job.py whose sibling folder holds FR-1's fr1_job.py, while the fr1_job already imported is another
    checkout's (this repository's): the second check refuses. Loaded with its own fr1_job, the same copy imports."""
    monkeypatch.setattr(sys, "path", list(sys.path))
    root, mine, theirs = _checkout(tmp_path / "co")
    monkeypatch.setitem(sys.modules, "fr1_job", fr1_job)
    assert Path(fr1_job.__file__).resolve() == (ROOT / J.TEMPLATE_PATH).resolve()      # the first check passes
    with pytest.raises(ImportError, match="another checkout than the one beside fr1b_job.py"):
        _exec_copy("fr1b_job_other_checkout", mine)
    own = _exec_copy("fr1_job", theirs)                     # the control: the copy's own fr1_job
    monkeypatch.setitem(sys.modules, "fr1_job", own)
    mod = _exec_copy("fr1b_job_own_checkout", mine)
    assert mod.fr1_job is own and mod.ROOT == root.resolve()
    assert sys.modules["fr1_job"] is own and "fr1b_job_other_checkout" not in sys.modules
    assert "fr1b_job_own_checkout" not in sys.modules and sys.modules["fr1b_job"] is J


def test_import_refuses_an_fr1_job_from_any_other_file(tmp_path, monkeypatch):
    """An fr1_job loaded from a file outside experiments/fr1_lrspike/ (a flat folder here), then this repository's
    fr1b_job.py: the first check refuses, before the sibling check is reached."""
    monkeypatch.setattr(sys, "path", list(sys.path))
    flat = tmp_path / "flat" / "fr1_job.py"
    flat.parent.mkdir()
    flat.write_bytes((FR1 / "fr1_job.py").read_bytes())
    stray = _exec_copy("fr1_job", flat)
    assert (stray.ROOT / J.TEMPLATE_PATH).resolve() != flat.resolve()
    monkeypatch.setitem(sys.modules, "fr1_job", stray)
    with pytest.raises(ImportError, match=re.escape("fr1_job was imported from fr1_job.py, not from "
                                                    "experiments/fr1_lrspike/fr1_job.py")):
        _exec_copy("fr1b_job_stray_fr1_job", FR1B / "fr1b_job.py")
    assert "fr1b_job_stray_fr1_job" not in sys.modules and sys.modules["fr1b_job"] is J


# ------------------------------------------------------------------------------------------
# stages, seeds, conditions, run ids
def test_stage_seed_blocks():
    assert J.STAGES == ("yield", "supply", "extension")
    assert J.STAGE_SEEDS == {"yield": tuple(range(700, 720)), "supply": tuple(range(720, 730)),
                             "extension": tuple(range(730, 800))}
    assert list(J.STAGE_SEEDS) == list(J.STAGES)
    for block in J.STAGE_SEEDS.values():
        assert isinstance(block, tuple) and all(type(x) is int for x in block)
    sets = [set(v) for v in J.STAGE_SEEDS.values()]
    assert sum(len(s) for s in sets) == len(set().union(*sets)) == 100
    assert set().union(*sets) == set(range(700, 800))
    assert not set().union(*sets) & J.USED_SEEDS


def test_used_seeds():
    assert isinstance(J.USED_SEEDS, frozenset)
    assert J.USED_SEEDS == fr1_job.USED_SEEDS | set(range(600, 700))
    for s in (0, 7, 100, 101, 200, 207, 297, 315, 327, 500, 507, 999, 600, 609, 610, 620, 699):
        assert s in J.USED_SEEDS, s
    for s in (8, 328, 599, 700, 719, 720, 799, 800):
        assert s not in J.USED_SEEDS, s


def test_conditions():
    assert J.CONDITIONS == {"I1": (45, 100, 10), "I2": (20, 100, 300)}
    for name, (m, s, k) in J.CONDITIONS.items():
        assert J.validate_spike(m, s, k) == (float(m), s, k)
        assert J.condition_of(m, s, k) == name and J.condition_of(float(m), s, k) == name
    for spike in ((45, 100, 11), (45, 101, 10), (20, 101, 299), (5, 100, 10), (1.0, 0, 0)):
        assert J.condition_of(*spike) is None, spike
    with pytest.raises(ValueError):
        J.condition_of(45, 395, 10)


def test_run_id_tags():
    assert fr1_job.spike_tag(*I1) == "m45_t100_k10" and fr1_job.spike_tag(*I2) == "m20_t100_k300"
    assert J.run_id("judgegate", "count_vowels", 700, *I1) == "fr1b_judgegate_count_vowels_s700_m45_t100_k10"
    assert J.run_id("judgegate", "is_prime", 701, *I2) == "fr1b_judgegate_is_prime_s701_m20_t100_k300"
    assert J.run_id("judge", "second_largest", 720, 45.0, 100, 10) == "fr1b_judge_second_largest_s720_m45_t100_k10"
    assert J.run_id("judge", "count_vowels", 799, 20.0, 100, 300) == "fr1b_judge_count_vowels_s799_m20_t100_k300"
    ids = set()
    for arm in J.ARMS:
        for task in J.TASKS:
            for seed in (700, 729, 799):
                for c in (I1, I2):
                    rid = J.run_id(arm, task, seed, *c)
                    assert rid == "fr1b_" + fr1_job.run_id(arm, task, seed, *c)[len("fr1_"):]
                    assert not rid.startswith("fr1_")
                    ids.add(rid)
    assert len(ids) == len(J.ARMS) * len(J.TASKS) * 3 * 2
    with pytest.raises(ValueError):
        J.run_id("judgegate", "count_vowels", 700, 45, 395, 10)


# ------------------------------------------------------------------------------------------
# B4: validate_run() takes both arms and refuses a seed outside its stage's block or in USED_SEEDS
@pytest.mark.parametrize("arm", ["judge", "judgegate"])
@pytest.mark.parametrize("stage,lo,hi", [("yield", 700, 719), ("supply", 720, 729), ("extension", 730, 799)])
def test_b4_both_arms_inside_the_block(arm, stage, lo, hi):
    for seed in (lo, hi):
        for task in J.TASKS:
            for c in (I1, I2):
                assert J.validate_run(arm, task, seed, stage, *c) == (float(c[0]), c[1], c[2])
    for seed in (lo - 1, hi + 1, 600, 699, 300, 999):
        with pytest.raises(ValueError, match="block"):
            J.validate_run(arm, "count_vowels", seed, stage, *I1)


def test_b4_a_seed_in_used_seeds_is_refused(monkeypatch):
    assert J.validate_run("judgegate", "is_prime", 701, "yield", *I1) == (45.0, 100, 10)
    monkeypatch.setattr(J, "USED_SEEDS", J.USED_SEEDS | {701})
    with pytest.raises(ValueError, match="USED_SEEDS"):
        J.validate_run("judgegate", "is_prime", 701, "yield", *I1)
    with pytest.raises(ValueError, match="USED_SEEDS"):
        J.validate_run("judge", "is_prime", 701, "yield", *I2)
    assert J.validate_run("judgegate", "is_prime", 702, "yield", *I1) == (45.0, 100, 10)


def test_b4_other_inputs_refused():
    for arm, task, seed, stage in (("open", "count_vowels", 700, "yield"), ("judge", "sum_list", 700, "yield"),
                                   ("judge", "count_vowels", 700, "screen"), ("judge", "count_vowels", 610, "pilot"),
                                   ("judge", "count_vowels", 620, "main"), ("judge", "count_vowels", True, "yield"),
                                   ("judge", "count_vowels", 700.0, "yield"),
                                   ("judge", "count_vowels", "700", "yield")):
        with pytest.raises(ValueError):
            J.validate_run(arm, task, seed, stage, *I1)
    for spike in ((45, 395, 10), (0.5, 0, 0), (101.0, 100, 10), (20, 100, 301), (45, 100.0, 10)):
        with pytest.raises(ValueError):
            J.validate_run("judgegate", "count_vowels", 700, "yield", *spike)


def _plan_rows(plan):
    """(stage, condition key or None, row) for every row of a plan file's stages."""
    out = []
    for stage, v in plan["stages"].items():
        if "runs" in v:
            out += [(stage, None, r) for r in v["runs"]]
        else:
            out += [(stage, c, r) for c, rows in v["runs_by_condition"].items() for r in rows]
    return out


@pytest.mark.parametrize("path", [PLAN_DRAFT, FR1B / "plan.json"], ids=["plan_DRAFT_fr1b", "plan"])
def test_every_plan_row_validates_and_names_a_condition(path):
    if not path.is_file():
        pytest.skip("%s is not here" % path.name)
    plan = json.loads(path.read_text(encoding="utf-8"))
    conds = {c: (v["spike_mult"], v["spike_start"], v["spike_len"]) for c, v in plan["conditions"].items()}
    assert conds == J.CONDITIONS
    rows = _plan_rows(plan)
    assert {st for st, _, _ in rows} == set(J.STAGES)
    ids, tally = [], {}
    for stage, key, (arm, task, seed, m, s, k) in rows:
        assert J.validate_run(arm, task, seed, stage, m, s, k) == (float(m), s, k)
        c = J.condition_of(m, s, k)
        assert c is not None and key in (None, c), (stage, key, c)
        ids.append(J.run_id(arm, task, seed, m, s, k))
        tally[(stage, c, arm)] = tally.get((stage, c, arm), 0) + 1
    assert len(ids) == len(set(ids))
    for c in J.CONDITIONS:                       # PRESPEC.md section 2's table
        assert tally.get(("yield", c, "judgegate")) == 9 and ("yield", c, "judge") not in tally
        assert tally.get(("supply", c, "judgegate")) == 15 and tally.get(("supply", c, "judge")) == 15
        assert tally.get(("extension", c, "judgegate")) == 42 and tally.get(("extension", c, "judge")) == 15


# PRESPEC.md section 2's table, seeds per stage and arm (x count_vowels, is_prime, second_largest), at each condition
SEEDS_TABLE = {("yield", "judgegate"): range(700, 703), ("yield", "judge"): range(0),
               ("supply", "judgegate"): range(720, 725), ("supply", "judge"): range(720, 725),
               ("extension", "judgegate"): range(730, 744), ("extension", "judge"): range(730, 735)}
TABLE_TEXT = {"yield": "700-702, each unit at both conditions",
              "supply": "720-724, twin and judge paired by (task, seed)",
              "extension": "twins 730-743, judge 730-734"}


@pytest.mark.parametrize("path", [FR1B / "PRESPEC.md", ROOT / "paper" / "drafts" / "neurips2027" / "paid_1212" /
                                  "PRESPEC_DRAFT.md"], ids=["PRESPEC", "PRESPEC_DRAFT"])
def test_seeds_table_is_prespecs_section_2(path):
    """SEEDS_TABLE above is PRESPEC section 2's run table (its seed column and its counts), not a value of its own."""
    if not path.is_file():
        pytest.skip("%s is not here" % path.name)
    text = path.read_text(encoding="utf-8").replace("\r\n", "\n")
    sec = text.split("\n## 2. ", 1)[1].split("\n## 3. ", 1)[0]
    rows = {}
    for line in sec.splitlines():
        cells = [x.strip() for x in line.strip().strip("|").split("|")]
        if len(cells) == 6 and cells[0].split(" ")[0] in J.STAGES:
            rows[cells[0].split(" ")[0]] = cells
    assert set(rows) == set(J.STAGES)
    for stage, cells in rows.items():
        assert cells[5] == TABLE_TEXT[stage], (stage, cells[5])
        twins, judges = int(re.match(r"\d+", cells[2]).group()), int(re.match(r"\d+", cells[3]).group())
        assert twins == len(J.TASKS) * len(SEEDS_TABLE[(stage, "judgegate")]), stage
        assert judges == len(J.TASKS) * len(SEEDS_TABLE[(stage, "judge")]), stage


@pytest.mark.parametrize("path", [PLAN_DRAFT, FR1B / "plan.json"], ids=["plan_DRAFT_fr1b", "plan"])
def test_every_plan_rows_seeds_are_prespecs_table(path):
    """The exact (arm, task, seed) set per stage and condition, and supply's twin and judge paired by (task, seed).
    A plan with the right counts on the wrong seeds fails here."""
    if not path.is_file():
        pytest.skip("%s is not here" % path.name)
    plan = json.loads(path.read_text(encoding="utf-8"))
    got = {}
    for stage, key, (arm, task, seed, m, s, k) in _plan_rows(plan):
        got.setdefault((stage, J.condition_of(m, s, k)), []).append((arm, task, seed))
    assert set(got) == {(st, c) for st in J.STAGES for c in J.CONDITIONS}
    for (stage, c), units in got.items():
        assert len(units) == len(set(units)), (stage, c)
        want = {(arm, task, seed) for (st, arm), seeds in SEEDS_TABLE.items() if st == stage
                for task in J.TASKS for seed in seeds}
        assert set(units) == want, (stage, c, sorted(set(units) ^ want))
    for c in J.CONDITIONS:
        assert {(t, s) for a, t, s in got[("yield", c)]} == {(t, s) for a, t, s in got[("yield", "I1")]}
        pairs = {arm: {(t, s) for a, t, s in got[("supply", c)] if a == arm} for arm in J.ARMS}
        assert pairs["judge"] == pairs["judgegate"] and len(pairs["judge"]) == 15, c


# ------------------------------------------------------------------------------------------
# bake(): validation before git
def test_bake_validates_before_any_git_call(monkeypatch, tmp_path):
    def no_git(*a):
        raise AssertionError("git was called")
    monkeypatch.setattr(fr1_job, "_git", no_git)
    for (arm, task, seed, stage), spike in ((("judgegate", "count_vowels", 600, "yield"), I1),
                                            (("judgegate", "count_vowels", 700, "screen"), I1),
                                            (("judgegate", "count_vowels", 720, "yield"), I1),
                                            (("open", "count_vowels", 700, "yield"), I1),
                                            (("judgegate", "count_vowels", 700, "yield"), (45, 395, 10))):
        with pytest.raises(ValueError):
            J.bake(arm, task, seed, stage, "HEAD", tmp_path, *spike)
    assert not any(tmp_path.iterdir())


def test_bake_refuses_a_commit_that_does_not_resolve(monkeypatch, tmp_path):
    monkeypatch.setattr(fr1_job, "_git", lambda *a: b"abc\n")
    with pytest.raises(RuntimeError, match="did not resolve"):
        J.bake("judgegate", "count_vowels", 700, "yield", "HEAD", tmp_path, *I1)
    assert not any(tmp_path.iterdir())


def test_uv_of():
    assert J.uv_of(b'UV = r"""abc"""\n') == "abc"
    assert J.uv_of(b"x = 1\n") is None and J.uv_of(b"\xff\xfe") is None and J.uv_of(b"def (:\n") is None


# ------------------------------------------------------------------------------------------
# bake() at HEAD (read-only git), B1 to B3
def _git(*args):
    r = subprocess.run(["git", "-C", str(ROOT), *args], capture_output=True)
    return r.returncode == 0, r.stdout


@pytest.fixture(scope="module")
def head():
    """HEAD's commit and FR-1's template blob there. clean: the working tree's template equals the blob (CRLF read
    as LF) and the blob is FR-1's bound version, the state in which bake() must work."""
    ok, out = _git("rev-parse", "--verify", "HEAD^{commit}")
    if not ok:
        pytest.skip("no git repository")
    sha = out.decode().strip()
    ok, blob = _git("cat-file", "blob", "%s:%s" % (sha, J.TEMPLATE_PATH))
    if not ok:
        pytest.skip("%s is not committed at HEAD" % J.TEMPLATE_PATH)
    tree = (ROOT / J.TEMPLATE_PATH).read_bytes().replace(b"\r\n", b"\n")
    return SimpleNamespace(sha=sha, blob=blob, clean=tree == blob and hashlib.sha256(blob).hexdigest() == BOUND)


def _need_clean(head):
    if not head.clean:
        pytest.skip("FR-1's template in the working tree or at HEAD is not the bound one (test_b2_real_tree covers it)")


@pytest.fixture(scope="module")
def baked(head, tmp_path_factory):
    """Two real bakes at HEAD: an I1 twin at the yield stage, with every git call and every Path.read_bytes
    recorded, and an I2 judge-arm run at the extension stage."""
    _need_clean(head)
    out = tmp_path_factory.mktemp("baked")
    calls, reads = [], []
    real_git, real_read = fr1_job._git, Path.read_bytes

    def git_spy(*a):
        calls.append(a)
        return real_git(*a)

    def read_spy(self):
        reads.append(Path(self).resolve())
        return real_read(self)

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(fr1_job, "_git", git_spy)
        mp.setattr(Path, "read_bytes", read_spy)
        j1, p1 = J.bake("judgegate", "count_vowels", 700, "yield", head.sha, out, *I1)
    j2, p2 = J.bake("judge", "second_largest", 730, "extension", head.sha, out, *I2)
    return SimpleNamespace(j1=Path(j1), p1=p1, j2=Path(j2), p2=p2, calls=calls, reads=reads, out=out)


def _tree_copy(base, data):
    """A temporary tree holding only FR-1's template, with the given bytes. -> the tree's root."""
    p = base / "tree" / J.TEMPLATE_PATH
    p.parent.mkdir(parents=True)
    p.write_bytes(data)
    return base / "tree"


def test_b1_reads_fr1_jobs_working_tree_and_its_blob_at_the_commit(head, baked):
    assert (ROOT / J.TEMPLATE_PATH).resolve() in baked.reads          # FR-1's fr1_job.py, working tree
    assert Path(J.__file__).resolve() not in baked.reads              # never fr1b_job.py's own bytes
    assert ("rev-parse", "--verify", "%s^{commit}" % head.sha) in baked.calls
    assert ("cat-file", "blob", "%s:%s" % (head.sha, J.TEMPLATE_PATH)) in baked.calls
    for path in (J.LOCK_PATH, J.GATE_PATH):                          # the lock and gate blobs, through fr1_job
        assert ("cat-file", "blob", "%s:%s" % (head.sha, path)) in baked.calls
    assert any("archive" in c and (fr1_job.PACKAGE_DIR + "/") in c for c in baked.calls)
    assert not any("fr1b" in " ".join(map(str, c)) for c in baked.calls)
    assert baked.p1["template_sha256"] == hashlib.sha256(head.blob).hexdigest() == BOUND


@pytest.mark.parametrize("eol", [b"\n", b"\r\n"])
def test_b1_a_tree_equal_to_the_blob_passes_crlf_read_as_lf(head, eol, tmp_path, monkeypatch):
    _need_clean(head)
    monkeypatch.setattr(J, "ROOT", _tree_copy(tmp_path, head.blob.replace(b"\n", eol)))
    monkeypatch.setattr(fr1_job, "package_tar", _never)
    with pytest.raises(_Reached):
        J.bake("judgegate", "is_prime", 701, "yield", head.sha, tmp_path / "out", *I2)


@pytest.mark.parametrize("change", ["constant", "appended", "truncated", "lone_cr", "comment"])
def test_b2_a_changed_tree_copy_makes_bake_refuse(head, change, tmp_path, monkeypatch):
    """A temporary checkout of fr1_job.py (its blob at HEAD), changed, stands in for the working tree. The real
    working tree is not touched."""
    _need_clean(head)
    real = hashlib.sha256((ROOT / J.TEMPLATE_PATH).read_bytes()).hexdigest()
    data = {"constant": head.blob.replace(b"MULT_MAX = 100.0", b"MULT_MAX = 90.0"),
            "appended": head.blob + b"# edited\n",
            "truncated": head.blob[:-1],
            "lone_cr": head.blob.replace(b"ASCII only.", b"ASCII\ronly.", 1),       # a CR with no LF after it
            "comment": head.blob.replace(b"ASCII only.", b"ASCII only!", 1)}[change]
    assert data != head.blob
    monkeypatch.setattr(J, "ROOT", _tree_copy(tmp_path, data))
    monkeypatch.setattr(fr1_job, "package_tar", _never)
    with pytest.raises(RuntimeError, match="differs from its committed version"):
        J.bake("judgegate", "count_vowels", 700, "yield", head.sha, tmp_path / "out", *I1)
    assert not (tmp_path / "out").exists()
    assert hashlib.sha256((ROOT / J.TEMPLATE_PATH).read_bytes()).hexdigest() == real


def test_b2_a_missing_template_makes_bake_refuse(head, tmp_path, monkeypatch):
    monkeypatch.setattr(J, "ROOT", tmp_path)
    monkeypatch.setattr(fr1_job, "package_tar", _never)
    with pytest.raises(RuntimeError, match="not in the working tree"):
        J.bake("judgegate", "count_vowels", 700, "yield", head.sha, tmp_path / "out", *I1)
    assert not (tmp_path / "out").exists()


def test_b2_real_tree(head, tmp_path, monkeypatch):
    """The real working tree at HEAD: bake() gets past its template checks exactly when the tree is clean."""
    monkeypatch.setattr(fr1_job, "package_tar", _never)
    if head.clean:
        with pytest.raises(_Reached):
            J.bake("judgegate", "count_vowels", 700, "yield", head.sha, tmp_path / "out", *I1)
    else:
        with pytest.raises(RuntimeError):
            J.bake("judgegate", "count_vowels", 700, "yield", head.sha, tmp_path / "out", *I1)


def test_bake_refuses_a_changed_fr1_job_even_when_committed(head, tmp_path, monkeypatch):
    """A later commit that changed fr1_job.py, with the tree matching it: the bound-SHA check refuses."""
    _need_clean(head)
    changed = head.blob.replace(b"MULT_MAX = 100.0", b"MULT_MAX = 90.0")
    assert changed != head.blob
    real_blob = fr1_job._blob
    monkeypatch.setattr(fr1_job, "_blob", lambda c, p: changed if p == J.TEMPLATE_PATH else real_blob(c, p))
    monkeypatch.setattr(J, "ROOT", _tree_copy(tmp_path, changed))
    monkeypatch.setattr(fr1_job, "package_tar", _never)
    with pytest.raises(RuntimeError, match="not FR-1's bound template"):
        J.bake("judgegate", "count_vowels", 700, "yield", head.sha, tmp_path / "out", *I1)
    monkeypatch.setattr(J, "ROOT", ROOT)
    monkeypatch.setattr(fr1_job, "_blob", real_blob)
    monkeypatch.setattr(J, "FR1_TEMPLATE_SHA256", "0" * 64)
    with pytest.raises(RuntimeError, match="not FR-1's bound template"):
        J.bake("judgegate", "count_vowels", 700, "yield", head.sha, tmp_path / "out", *I1)
    assert not (tmp_path / "out").exists()


def test_bake_refuses_when_the_uv_in_memory_is_not_the_blobs(head, tmp_path, monkeypatch):
    _need_clean(head)
    assert J.uv_of(head.blob) == fr1_job.UV
    edited = fr1_job.UV.replace("PROBE_N, PROBE_EVERY = 16, 5", "PROBE_N, PROBE_EVERY = 16, 6")
    assert edited != fr1_job.UV
    monkeypatch.setattr(fr1_job, "UV", edited)
    monkeypatch.setattr(fr1_job, "package_tar", _never)
    with pytest.raises(RuntimeError, match="UV template in memory"):
        J.bake("judgegate", "count_vowels", 700, "yield", head.sha, tmp_path / "out", *I1)
    assert not (tmp_path / "out").exists()


def test_b3_fr1b_jobs_own_bytes_are_not_the_template(head):
    """A literal copy of fr1_job.bake()'s check (this module's own bytes against the template blob) would refuse."""
    assert Path(J.__file__).read_bytes().replace(b"\r\n", b"\n") != head.blob


def test_b3_bake_works_whatever_fr1b_jobs_own_bytes_are(head, baked, tmp_path):
    """A copy of fr1b_job.py with other bytes, loaded from a temporary folder, bakes the same job, byte for byte."""
    src = Path(J.__file__).read_bytes().replace(b"\r\n", b"\n")
    variant = src.replace(b"FR-1b JOB MODULE", b"FR-1b JOB MODULE (a variant)", 1) + b"# other bytes\n"
    assert variant != src
    path = tmp_path / "a" / "b" / "fr1b_job_variant.py"
    path.parent.mkdir(parents=True)
    path.write_bytes(variant)
    spec = importlib.util.spec_from_file_location("fr1b_job_variant", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    assert mod.fr1_job is fr1_job and mod.ROOT == ROOT
    job, prov = mod.bake("judgegate", "count_vowels", 700, "yield", head.sha, tmp_path / "out", *I1)
    assert Path(job).read_bytes() == baked.j1.read_bytes()
    assert prov == baked.p1 and prov["template_sha256"] == BOUND


def test_b3_the_baked_jobs_carry_fr1s_template_sha256(head, baked):
    for job, prov, row in ((baked.j1, baked.p1, ("judgegate", "count_vowels", 700, "yield", I1)),
                           (baked.j2, baked.p2, ("judge", "second_largest", 730, "extension", I2))):
        arm, task, seed, stage, (m, s, k) = row
        rid = J.run_id(arm, task, seed, m, s, k)
        src = job.read_text(encoding="ascii")
        assert job == baked.out / rid / "job.py" and prov["run_id"] == rid
        assert prov["template_sha256"] == BOUND and prov["git_commit"] == head.sha
        assert ('TEMPLATE_SHA256, LOCK_SHA256, GATE_SHA256 = "%s", "%s", "%s"'
                % (BOUND, prov["lock_sha256"], prov["gate_sha256"])) in src
        assert 'ARM, TASK, SEED, STAGE, RUN_ID = "%s", "%s", %d, "%s", "%s"' % (arm, task, seed, stage, rid) in src
        assert "SPIKE_MULT, SPIKE_START, SPIKE_LEN = %r, %d, %d" % (float(m), s, k) in src
        assert prov["job_sha256"] == hashlib.sha256(job.read_bytes()).hexdigest()
        assert hashlib.sha256((job.parent / "job.py.lock").read_bytes()).hexdigest() == prov["lock_sha256"]
        assert (prov["spike_mult"], prov["spike_start"], prov["spike_len"]) == (float(m), s, k)
        assert b"\r\n" not in job.read_bytes()
        J.strip_fr1(src)                                 # the FR1 blocks are all there, in order


def test_baked_job_is_fr1s_job_but_for_the_run_line(head, baked, tmp_path):
    """fr1_job.bake() at the same commit, for an FR-1 row with the same spike: the two jobs differ in the one line
    that names the arm, task, seed, stage and run id. Template, package, lock and gate are FR-1's."""
    j0, p0 = fr1_job.bake("judgegate", "count_vowels", 600, "screen", head.sha, tmp_path, *I1)
    fr1_src, src = Path(j0).read_text(encoding="ascii"), baked.j1.read_text(encoding="ascii")
    line = 'ARM, TASK, SEED, STAGE, RUN_ID = "%s", "%s", %d, "%s", "%s"'
    a = line % ("judgegate", "count_vowels", 700, "yield", "fr1b_judgegate_count_vowels_s700_m45_t100_k10")
    b = line % ("judgegate", "count_vowels", 600, "screen", "fr1_judgegate_count_vowels_s600_m45_t100_k10")
    assert src.count(a) == 1 and fr1_src.count(b) == 1
    assert src.replace(a, b) == fr1_src
    assert (baked.j1.parent / "job.py.lock").read_bytes() == (Path(j0).parent / "job.py.lock").read_bytes()
    same = ("git_commit", "package_sha256", "template_sha256", "lock_sha256", "gate_sha256", "spike_mult",
            "spike_start", "spike_len")
    assert {k: baked.p1[k] for k in same} == {k: p0[k] for k in same}


# ------------------------------------------------------------------------------------------
def test_cli(monkeypatch, capsys):
    got = []

    def fake_bake(*a):
        got.append(a)
        return Path("out") / "job.py", {"run_id": "r"}
    monkeypatch.setattr(J, "bake", fake_bake)
    assert J.main(["--bake", "judgegate", "count_vowels", "700", "yield", "HEAD", "out", "--spike-mult=45",
                   "--spike-start=100", "--spike-len=10"]) == 0
    assert got == [("judgegate", "count_vowels", 700, "yield", "HEAD", "out", 45.0, 100, 10)]
    assert json.loads(capsys.readouterr().out)["run_id"] == "r"
    assert J.main(["--bake", "judgegate"]) == 2 and J.main([]) == 2 and len(got) == 1


def test_build_choices_carry_their_labels():
    """Each build choice beyond the design opens with a CHOICE line and is followed, before the next choice, by its own
    DELEGATED line, the whole sentence on one line (the brief: one DELEGATED line per choice, not one over many)."""
    delegated = ("DELEGATED 2026-12-13: chosen by the assistant on the author's instruction; he has not read the final "
                 "text and can veto it.")
    lines = J.__doc__.splitlines()
    at = [i for i, line in enumerate(lines) if line.startswith("CHOICE (made after the data): ")]
    assert len(at) >= 4
    assert sum(line.startswith("DELEGATED") for line in lines) == len(at)
    for start, end in zip(at, at[1:] + [len(lines)]):
        own = [lines[i] for i in range(start + 1, end) if lines[i].startswith("DELEGATED")]
        assert own == [delegated], lines[start]


def test_own_files_are_ascii_and_carry_no_ids_or_local_paths():
    # Each entry is split in two, so this file's own text never holds what it looks for.
    bad = (":/" + "Users", ":\\" + "Users", "/c/" + "Users", "One" + "Drive", "arn" + ":aws", "/" + "home/")
    for rel in OWN:
        text = (FR1B / rel).read_text(encoding="utf-8")
        text.encode("ascii")
        for b in bad:
            assert b not in text, (rel, b)
        assert not re.search(r"(?<![0-9A-Za-z])\d{12}(?![0-9A-Za-z])", text), rel        # an account-id shape
        assert not re.search(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+\.[A-Za-z]{2,}", text), rel  # an email shape
