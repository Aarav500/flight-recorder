import sys; sys.dont_write_bytecode = True  # noqa: E401,E702  first statement: leave no __pycache__ anywhere
# Checks for launch cpu5, run on the same instance type before it (launch cpu5t, task cpu5checks; README.md, section
# "cpu5t"). Written 2026-12-21. Synthetic fixtures and the repository's code files only: its bundle holds no run file
# and no judge result, and it computes no estimand. ASCII only.
#
#   1. timing: C24's analysis and then its supplement on a full-size synthetic fixture (96 runs, 4 judges), in one
#      process, with each part's wall time and the peak memory. cpu5 gives them 40 and 18 minutes.
#   2. the port's and the supplement's tests on Linux, two suites at a time beside the timing (4 physical cores).
#      Left out: the tests that need git or run data, which the instance doesn't have (NOT_HERE). They run on the
#      author's machine.
#
# Every part's output goes to runs/kjudge/checks/<part>.log, and a stack sample every 20 s of the timing to
# timing_stacks.log. It stops itself after LIMIT_S, before the runner's 20 min, so a slow part still leaves its logs.
# Exit 0 only when every part exited 0.
#
#     uv run --no-project --python 3.13.14 --with numpy==2.4.3 --with scipy==1.17.1 --with pytest==9.0.3 \
#         python -B experiments/cpu_runner/cpu5_checks.py
import os  # noqa: E402
import subprocess  # noqa: E402
import tempfile  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
SELF = "experiments/cpu_runner/cpu5_checks.py"
KJ, SUPP = "experiments/kjudge_e1b", "experiments/kjudge_supp"
for _p in (KJ, SUPP, KJ + "/tests/fixtures/analysis"):
    if str(ROOT / _p) not in sys.path:
        sys.path.insert(0, str(ROOT / _p))

OUT = "runs/kjudge/checks"
LIMIT_S = 18 * 60 + 30
TASK_TIMEOUT_MIN = 20                      # the most that fits cpu5t's USD 0.25 line (launch_cpu_aws.max_timeout_sum)
PORT = KJ + "/tests/test_kjudge_cpu_task.py"
E2E = PORT + "::test_port_end_to_end_on_the_fixture_changes_no_number"
GUARDS = tuple(PORT + "::" + t for t in (
    "test_port_in_real_mode_passes_the_freeze_and_module_pin_checks",
    "test_a_changed_byte_or_record_entry_refuses_a_real_run",
    "test_the_guards_see_the_port_and_still_refuse_everything_else"))
NOT_HERE = tuple(PORT + "::" + t for t in (
    "test_record_is_current_with_git_head_and_matches_the_working_tree",         # git
    "test_check_head_run_for_real_in_a_throwaway_repository",                    # git
    "test_no_tracked_file_in_the_folder_changed",                                # git
    "test_missing_is_empty_in_the_working_tree",                                 # run data, from here on
    "test_task_entry_matches_the_contract", "test_needs_hold_every_pin_the_record_and_the_unpinned_reads",
    "test_main_refusals", "test_main_commands_and_exit_codes"))
TESTS = (("port_end_to_end", (E2E,)), ("port_guards", GUARDS),
         ("port_rest", (PORT,) + tuple(a for t in (E2E,) + GUARDS + NOT_HERE for a in ("--deselect", t))),
         ("supplement", (SUPP + "/tests/test_kjudge_supp.py",)))
AT_ONCE = 2


def needs():
    """The code, plan and test files the checks read. No run data: kjudge_needs.DATA is left out."""
    import kjudge_needs as N
    out = [p for p in N.needs() if p not in N.DATA]
    out += [SUPP + "/kjudge_supp.py", SUPP + "/PRESPEC.md", SUPP + "/PRESPEC.sha256", SUPP + "/tests", KJ + "/tests",
            SELF, "experiments/cpu_runner/launch_cpu_aws.py", "experiments/cpu_runner/run_tasks.py",
            "experiments/cpu_runner/launch5_tasks.json", "experiments/fr1_lrspike/fr1_job.py"]
    assert not [p for p in out if p.startswith("runs/")]
    return list(dict.fromkeys(out))


def task_entry():
    """The one task of launch cpu5t (launch5t_tasks.json)."""
    import kjudge_needs as N
    return {"id": "cpu5checks", "cmd": ["python", "-B", SELF], "python": N.TASK_PYTHON,
            "with": list(N.TASK_WITH) + ["pytest==9.0.3"], "timeout_min": TASK_TIMEOUT_MIN, "outputs": [OUT],
            "needs": needs()}


def peak_mb():
    try:
        import resource
    except ImportError:                                             # Windows
        return None
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0


def timing(tmp, n_per_task=16):
    """Times C24's analysis and the supplement on one synthetic fixture under tmp (a new folder)."""
    import faulthandler
    import analyze_kjudge as A
    import kjudge_supp as S
    import make_e1b_fixture as F
    tmp = Path(tmp)
    tmp.mkdir(parents=True)

    def say(what, t0):
        mb = peak_mb()
        print("%-12s %7.1f s   peak memory %s" % (what, time.time() - t0, "?" if mb is None else "%d MB" % mb),
              flush=True)
    (ROOT / OUT).mkdir(parents=True, exist_ok=True)
    with open(ROOT / OUT / "timing_stacks.log", "w", encoding="utf-8") as stacks:
        faulthandler.dump_traceback_later(20, repeat=True, file=stacks)
        t0 = time.time()
        fx = F.make_fixture(tmp / "e1b", seed=0, n_per_task=n_per_task)
        judges = {"mistral7b_v03": {"kind": "good", "seed": 1, "lead": 30},
                  "phi4_mini": {"kind": "good", "seed": 2, "lead": 30}, "granite33_2b": {"kind": "good", "seed": 3},
                  "smollm2_1p7b": {"kind": "g3_fail"}}
        F.write_launches(tmp / "launches.json", [F.write_results(tmp / "results", "kjudge_e1b_a1", fx, judges)])
        common = {"results_root": tmp / "results", "e1b_main": fx["e1b_main"], "e1b_results": fx["e1b_results"],
                  "xb4": fx["xb4"], "j3": F.write_j3(tmp / "j3", fx), "launches": tmp / "launches.json",
                  "run_ids": ["kjudge_e1b_a1"], "fixture": True, "mem_probe": lambda: (9000000, 9000000),
                  "sleep": lambda s: None}
        del fx
        say("fixture", t0)
        t0 = time.time()
        r = A.analyze(dict(common, out=tmp / "c24", derived=tmp / "der"))
        assert r["stopped"] is None, r["stopped"]
        say("C24 analysis", t0)
        t0 = time.time()
        S.analyze(dict(common, c24_out=tmp / "c24", out=tmp / "supp"))
        say("supplement", t0)
        faulthandler.cancel_dump_traceback_later()
    return 0


def main(limit_s=LIMIT_S):
    import kjudge_needs as N
    start = time.time()
    out = ROOT / OUT
    out.mkdir(parents=True, exist_ok=True)
    for rel in N.ADDED + (N.ANALYSIS, SUPP + "/kjudge_supp.py", SUPP + "/PRESPEC.md"):
        print("LF SHA-256 %s %s" % (N.sha256_lf((ROOT / rel).read_bytes()), rel), flush=True)
    tmp = Path(tempfile.mkdtemp(prefix="cpu5checks_"))
    one = dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")        # the tests only, not the timing
    waiting = [(n, [sys.executable, "-B", "-m", "pytest", "-q", "-p", "no:cacheprovider", "--durations=5",
                    "--basetemp=%s" % (tmp / n)] + list(args), one) for n, args in TESTS]
    running, ended = {}, {}

    def begin(name, cmd, env):
        log = open(out / (name + ".log"), "wb")
        running[name] = (subprocess.Popen(cmd, cwd=str(ROOT), env=env, stdin=subprocess.DEVNULL, stdout=log,
                                          stderr=subprocess.STDOUT), log, time.time())
    begin("timing", [sys.executable, "-B", str(ROOT / SELF), "time", str(tmp / "full")], None)
    while running:
        while waiting and len([n for n in running if n != "timing"]) < AT_ONCE:
            begin(*waiting.pop(0))
        late = time.time() - start > limit_s
        for name, (p, log, t0) in list(running.items()):
            if late and p.poll() is None:
                p.kill()
                p.wait()
                ended[name] = "STOPPED at the %d s limit" % limit_s
            elif p.poll() is not None:
                ended[name] = "exit %d" % p.returncode
            else:
                continue
            log.close()
            del running[name]
            print("%-16s %s after %.0f s" % (name, ended[name], time.time() - t0), flush=True)
        if late:
            ended.update((w[0], "NOT STARTED") for w in waiting)
            waiting.clear()
        time.sleep(0.5)
    for name in ended:
        f = out / (name + ".log")
        print("\n== %s: %s" % (name, ended[name]))
        print("\n".join(f.read_text(encoding="utf-8", errors="replace").splitlines()[-25:]) if f.is_file() else "")
    ok = len(ended) == len(TESTS) + 1 and set(ended.values()) == {"exit 0"}
    print("\nCHECKS %s" % ("PASSED" if ok else "FAILED"), flush=True)
    return 0 if ok else 1


if __name__ == "__main__":
    if sys.argv[1:2] == ["time"] and len(sys.argv) == 3:
        raise SystemExit(timing(sys.argv[2]))
    if sys.argv[1:]:
        raise SystemExit("usage: cpu5_checks.py")
    raise SystemExit(main())
