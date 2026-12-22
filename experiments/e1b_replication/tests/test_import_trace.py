"""Contract 9.3: every repository file that --plan, the dry run and analyze_repl's fixture mode import is in
PRESPEC.md's pins (section 13), and every launch file is too. Each runs as a subprocess of the clone with
sys.modules dumped at exit. ASCII only."""
import pytest

from conftest import LANE, fake_env, prespec_pin_paths, run_traced


@pytest.fixture(scope="module")
def pins(clone):
    paths = prespec_pin_paths(clone.path(LANE + "/PRESPEC.md").read_text(encoding="ascii"))
    assert len(paths) == len(set(paths))
    return set(paths)


def _unpinned(files, pins):
    return sorted(f for f in files if f not in pins)


def test_plan_imports_are_pinned(clone, pins, tmp_path):
    rc, out, files = run_traced(clone, LANE + "/launch_repl_aws.py", ["main", "--plan"], fake_env(tmp_path / "s"),
                                tmp_path / "trace")
    assert rc == 0, out[-3000:]
    assert LANE + "/launch_repl_aws.py" in files and LANE + "/e1b_repl_job.py" in files, files
    assert _unpinned(files, pins) == []


def test_dry_run_imports_are_pinned(clone, pins, tmp_path):
    rc, out, files = run_traced(clone, LANE + "/launch_repl_aws.py", ["smoke_b", "--commit=" + clone.commit],
                                fake_env(tmp_path / "s"), tmp_path / "trace")
    assert rc == 0, out[-3000:]
    assert {LANE + "/diffcheck.py", LANE + "/riders/rider_bundle.py"} <= set(files), files
    assert _unpinned(files, pins) == []


def test_analysis_imports_are_pinned(kill_run, pins):
    rc, out, files, _fx = kill_run
    assert rc == 0, out[-3000:]
    assert {LANE + "/analyze_repl.py", "experiments/e1b_primary.py", LANE + "/exact_tests.py"} <= set(files), files
    assert _unpinned(files, pins) == []


def test_launch_files_are_pinned(clone, pins):
    import launch_repl_aws as L
    assert sorted(set(L.launch_files()) - pins) == []
