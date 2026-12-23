import sys; sys.dont_write_bytecode = True  # noqa: E401,E702  first statement: leave no __pycache__ anywhere
# One task of launch phasec on the AWS CPU runner: the frozen phase-B commands of one lane, unchanged. phasec_start.py
# starts it, after comparing it with its pin. It holds no rule, threshold or number of any lane and changes no frozen
# file; PORT_NOTES.md says what differs from the frozen texts.
#
# The wrapper is launch phaseb's (experiments/c13_c17_port/phaseb_task.py), which already ran on AWS and isn't edited:
# this loads a private copy of it as T, gives it this launch's lists (phasec_needs.py) and commands, and calls it. Its
# header says what it checks before the first command, when it stops and what it records.
#
#     python -B experiments/cpu_port_c18_c22/phasec_task.py <c19 | c18 | c20 | c21 | c22>
import json  # noqa: E402
from pathlib import Path  # noqa: E402

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
import phasec_needs as PN  # noqa: E402

N = PN.N
T = PN.load_private(PN.PHASEB + "/phaseb_task.py", "_phaseb_task_for_phasec")
TRIAL = PN.FOLDER + "/phasec_trial.py"

# ------------------------------------------------------------------------------------------ checks after a command
# None of these reads a rate, a count or a verdict's direction. They find what a missing file or a machine difference
# would leave out of an output without a word.
HOOKS = (PN.C18 + "/c18_common.py", PN.C20 + "/c20_hook.py", PN.C22 + "/c22_methods.py")
NO_HOOK = tuple(sorted((N.C13, N.C14, N.C15, N.C16, "experiments/c17_out_of_family", PN.C21)))
XB11_FINDINGS = ("not run: a Gate X check failed", "not run: Gate X schema")        # C19's reasons, not the port's
C19_READ = "read from experiments/c19_protocol_tests/out/c19_real.json"             # c18_run.py, c19_verdicts


def all_pass(folder, name="gates_rerun.txt"):
    return lambda root: T.last_line(root, folder + "/" + name, "ALL PASS")


def read_json(root, rel):
    """(the file's JSON object, []) or (None, [why not])."""
    try:
        d = json.loads((root / rel).read_text(encoding="utf-8"))
        if isinstance(d, dict):
            return d, []
        why = "not an object"
    except (OSError, ValueError) as e:
        why = type(e).__name__
    return None, ["%s is unreadable (%s)" % (rel, why)]


def verdicts(row, part):
    """The verdicts in a C19 row's "checks" or "protocol" part."""
    return [v.get("verdict") for v in (row.get(part) or {}).values() if isinstance(v, dict)]


def c19_doc_problems(d):
    """[] when C19 reached a verdict on everything: every hook module it should find has a row, every row has its
    checks, no target failed to score at all, and the child process that scores each one again ran. A FAIL, or an
    ERROR short of all five checks, passes here, because its PRESPEC.md keeps those in the output and goes on (lines
    299, 663 to 668 and 700 to 711). The trial before it is stricter (phasec_trial.py)."""
    rows = [r for r in d.get("targets") or [] if isinstance(r, dict)]
    bad = [] if d.get("complete") is True else ["C19's output does not say it is complete"]
    names = [str(r.get("name")) for r in rows if r.get("group") == "T5"]
    bad += ["%s has no row in C19's output" % m for m in HOOKS if not any(n.startswith(m + ": ") for n in names)]
    if tuple(d.get("lanes_without_hook") or ()) != NO_HOOK:
        bad.append("C19's scan did not list the six lanes without a hook")
    bad += ["C19 ran no checks for %s" % r.get("name") for r in rows if r.get("checks") is None
            and not (r.get("group") == "XB11" and str(r.get("note")).startswith(XB11_FINDINGS))]
    unscored = [r for r in rows if r.get("checks") and all(v == "ERROR" for v in verdicts(r, "checks"))]
    bad += ["C19 could not score %s" % r.get("name") for r in unscored]
    child = [(r.get("protocol") or {}).get("t2b_process") or {} for r in rows
             if r.get("checks") is not None and r.get("group") != "XB11" and r not in unscored]
    if any(c.get("verdict") in (None, "ERROR") or c.get("refused_outside_scoring") for c in child):
        bad.append("C19's child process (J1 T2(b)) failed on this machine")
    if (d.get("j1_t6b_leak_screen") or {}).get("verdict") in (None, "ERROR"):
        bad.append("C19's leak screen (J1 T6(b)) did not run")
    return bad


def c19_problems(root, out=PN.C19 + "/out"):
    d, bad = read_json(root, out + "/c19_real.json")
    return all_pass(out)(root) + (bad or c19_doc_problems(d))


def c18_problems(root, out=PN.C18 + "/out"):
    """[] when C18 read C19's verdicts whole. Without them it prints "not available" and exits 0."""
    d, bad = read_json(root, out + "/c18.json")
    bad = all_pass(out)(root) + bad
    if d is not None and (d.get("c19") or {}).get("source") != C19_READ:
        bad.append("C18's output does not say it read C19's verdicts")
    return bad


def c20_problems(root, out=PN.C20 + "/out"):
    """[] when C20 used C14's output. It does on the author's machine (test_guards.py). When it doesn't, it drops the
    onset row and exits 0."""
    d, bad = read_json(root, out + "/c20.json")
    bad = all_pass(out)(root) + bad
    if d is not None:
        said = [str(f.get("c14_status")) for f in (d.get("families") or {}).values()]
        if len(said) != 2 or not all(s.startswith("used: ") for s in said):
            bad.append("C20's output does not say it used C14's")
    return bad


def recheck_problems(root, folder=PN.C21 + "/verify"):
    """[] when the first line of C21's second-way check is its pass line (others may follow it)."""
    try:
        first = (root / folder / "recheck.txt").read_text(encoding="utf-8").splitlines()[:1]
    except (OSError, ValueError) as e:
        return ["%s/recheck.txt is unreadable (%s)" % (folder, type(e).__name__)]
    return [] if first == ["RECHECK PASS"] else ["%s/recheck.txt does not start with RECHECK PASS" % folder]


def c22_problems(root, verify=PN.C22 + "/verify"):
    """[] when C22's gates passed and M5 is in. C22 drops M5, and goes on, when it can't see C18's freeze."""
    bad = all_pass(verify, "gates_c22.txt")(root)
    try:
        m5 = any(ln.startswith("G5: M5 in") for ln in (root / verify / "gates_c22.txt").read_text(
            encoding="utf-8").splitlines())
    except (OSError, ValueError):
        m5 = False
    return bad + ([] if m5 else ["C22's gate file does not say M5 is in"])


# ------------------------------------------------------------------------------------------ the frozen commands
def step(name, script, args, files, check):
    return T.step(name, script, args, files, check)


STEPS = {
    "c19": [
        # not a lane's command: C19's program on made-up data, in a temporary folder. Its child process has never
        # passed on Linux, so this has to work here before the real run is read. Exit 9 when it doesn't.
        step("c19_trial", TRIAL, [], [], None),
        step("c19_run", PN.C19 + "/c19_run.py", ["--real", "--out", PN.C19 + "/out"],
             T.under(PN.C19 + "/out", "gates_rerun.txt", "c19_real.json", "c19_real.txt"), c19_problems)],
    "c18": [
        step("c18_run", PN.C18 + "/c18_run.py", [],
             T.under(PN.C18 + "/out", "gates_rerun.txt", "c18.json", "c18.txt", "per_run.json", "labels.json",
                     "snip_c18_table.tex", "scores_e1b.npz", "scores_fr1.npz"), c18_problems)],
    "c20": [
        step("c20_run", PN.C20 + "/c20_run.py", [],
             T.under(PN.C20 + "/out", "gates_rerun.txt", "c20.json", "c20.txt", "labels.json", "rows_e1b.json",
                     "rows_e1.json", "rows_xb11.json", "scores_e1b.npz", "scores_e1.npz", "derived_e1b.npz",
                     "derived_e1.npz", "derived_fr1.npz"), c20_problems)],
    "c21": [
        step("c21_run", PN.C21 + "/c21_run.py", [],
             T.under(PN.C21 + "/out", "gates_rerun.txt", "c21.json", "c21.txt", "c21_draws.npz"),
             all_pass(PN.C21 + "/out")),
        step("c21_recheck", PN.C21 + "/c21_recheck.py", [], T.under(PN.C21 + "/verify", "recheck.txt"),
             recheck_problems)],
    "c22": [
        step("c22_run", PN.C22 + "/c22_run.py", ["--out", PN.CACHE_OUT],
             T.under(PN.C22 + "/out", "gates_rerun.txt", "c22.json", "c22.txt", "rows_e1b.json", "labels.json",
                     "scores_e1b.npz") + T.under(PN.C22 + "/verify", "gates_c22.txt"), c22_problems)],
}


class StandIns(T.StandIns):
    """The earlier wrapper's, with the memory query's text read from the folder that program is in. No lane here asks
    it: on Linux their memory rule reads /proc/meminfo. It stays because the wrapper checks both."""

    def asked(self):
        return list(PN.load_private(N.POWERSHELL_PY, "_standin_powershell_for_phasec").ASKED)


PN.set_all(T, dict(
    N=N, STEPS=STEPS, StandIns=StandIns,
    GUARD_NOTE=("No git ran here. The frozen guards asked standin_git.py, which answers from "
                "phasec_head_record.json; the launcher compared that record with real git before the launch.")),
    "phaseb_task.py")


if __name__ == "__main__":
    raise SystemExit(T.main())
