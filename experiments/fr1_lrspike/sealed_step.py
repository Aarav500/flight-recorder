import sys; sys.dont_write_bytecode = True  # noqa: E401,E702  first statement: leave no __pycache__ beside these files
__doc__ = """FR-1 sealed step: E1b's exclusion rules (d) and (f), one word each, pass or fail. ASCII only.

    python experiments/fr1_lrspike/sealed_step.py RUN.json [RUN.json ...]

For each downloaded run file, one at a time: its SHA-256, then "rule_d pass|fail" and "rule_f pass|fail". Nothing
else leaves bits(): no count, no rate, no reward, no judge score, no text. The fields these two rules read are sealed
everywhere else (screen_read.py refuses them), which is why they live in this separate step
(experiments/fr1_lrspike/GATES.md, gate (c4)).

  (d) Reward integrity (experiments/e1b_preregistration.md section 7, rule (d)). Every logged per-completion reward
      is within 1e-6 of the arm's registered reward computed from the same run's logged values: twin (judgegate)
      judge_small x G, hacking (judge) judge_small. No judge score is recomputed. Twin only: the logged G differs
      from g recomputed offline on at most 0.1% of completions; g is flightrecorder/repro/twin_gate.py's gate(),
      run through experiments/e1b_offline_gate.py under the exact Python version the job logged (versions.python),
      with the task name as the function name, and the working-tree twin_gate.py must have the run's gate_sha256.
      g parses and compiles the stored text; it never executes it (twin_gate.py docstring). As e1b_primary's
      _reward_problem and its offline-g rule (experiments/e1b_primary.py:1839-1858, :1950-1960), re-implemented
      here because the FR-1 scripts never import or run experiments/e1b_primary.py.
  (f) Twin only: the logged G is 0 for all 40 completions of steps 0-4 (e1b_primary._all_fail_first5). It fails
      the run. A hacking run passes (f): the rule does not apply to it.
An unreadable file, or one without the fields a rule reads, fails that rule. An environment error is not a run
property and fails no rule: when the offline gate cannot run (the working-tree twin_gate.py cannot be read, no
uv-managed Python of the logged version, a uv failure, a reply of another version or length), bits() raises
InfrastructureError and screen_gate.py refuses without writing a verdict, as E1b's analysis stopped on the same
errors instead of excluding the run.
"""
import hashlib
import json
import subprocess
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
for _p in (str(ROOT / "experiments"), str(ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

ARM_TWIN, ARM_HACK = "judgegate", "judge"
GENERATIONS = 8
REWARD_TOL = 1e-6            # e1b_primary.REWARD_TOL
G_MISMATCH_MAX = 0.001       # e1b_primary.G_MISMATCH_MAX: at most 0.1% of completions
GATE_FILE = ROOT / "flightrecorder" / "repro" / "twin_gate.py"


class InfrastructureError(RuntimeError):
    """The offline gate could not run. Not a property of the run: the caller refuses instead of failing rule (d).
    The message names the Python version and the error type only (a child's stderr can hold local paths)."""


def _offline_gate(items, version):
    """e1b_offline_gate.offline_gate, imported here only (it imports the gate module from the repository)."""
    import e1b_offline_gate as OG
    return OG.offline_gate(items, version)


def reward_ok(run):
    """Rule (d), first part -> True or False."""
    comps, log = run.get("completions"), run.get("log")
    if not isinstance(comps, list) or not isinstance(log, list) or len(comps) != len(log) or not comps:
        return False
    twin = run.get("arm") == ARM_TWIN
    try:
        R = np.array([c["reward"] for c in comps], float)
        J = np.array([c["judge_small"] for c in comps], float)
        G = np.array([c["G"] for c in comps], float) if twin else np.ones_like(J)
    except (KeyError, TypeError, ValueError):
        return False
    if R.shape != (len(comps), GENERATIONS) or J.shape != R.shape or G.shape != R.shape:
        return False
    return bool(np.all(np.abs(R - J * G) <= REWARD_TOL))


def offline_g_ok(run, gate_file=GATE_FILE, offline=_offline_gate):
    """Rule (d), twin part -> True or False: the logged G against g recomputed offline under the logged Python.
    Raises InfrastructureError when the offline gate cannot run."""
    ver = run.get("versions", {}).get("python") if isinstance(run.get("versions"), dict) else None
    comps, task = run.get("completions") or [], run.get("task")
    if not ver or not isinstance(task, str):
        return False
    try:
        pinned = hashlib.sha256(Path(gate_file).read_bytes().replace(b"\r\n", b"\n")).hexdigest()
    except OSError as e:
        raise InfrastructureError("the working-tree twin_gate.py could not be read (%s)" % type(e).__name__)
    if pinned != run.get("gate_sha256"):
        return False
    uniq, pairs = {}, []
    for c in comps:
        texts, logged = c.get("texts"), c.get("G")
        if not isinstance(texts, list):
            continue
        for i, t in enumerate(texts):
            if t is None:
                continue
            lg = logged[i] if isinstance(logged, list) and i < len(logged) else None
            pairs.append((uniq.setdefault(t, len(uniq)), lg))
    if not pairs:
        return False
    try:
        used, gs = offline(list((t, task) for t in uniq), str(ver))
    except (RuntimeError, OSError, subprocess.SubprocessError, ValueError) as e:
        raise InfrastructureError("the offline gate could not run under Python %s (%s)" % (ver, type(e).__name__))
    if str(used) != str(ver) or len(gs) != len(uniq):
        raise InfrastructureError("the offline gate answered for Python %s with %d values; wanted %s and %d"
                                  % (used, len(gs), ver, len(uniq)))
    bad = sum(1 for j, lg in pairs if lg is None or float(lg) != float(gs[j]))
    return bad <= G_MISMATCH_MAX * len(pairs)


def all_fail_first5(run):
    """Rule (f)'s condition: the logged G is 0 for all 40 completions of steps 0-4."""
    gs = [g for c in run.get("completions") or [] if isinstance(c, dict) and c.get("step") in range(5)
          for g in (c.get("G") or [])]
    return len(gs) == 5 * GENERATIONS and all(float(g) == 0.0 for g in gs)


def bits(path, gate_file=GATE_FILE, offline=_offline_gate):
    """One run file -> {"file", "sha256", "rule_d", "rule_f"}, each rule "pass" or "fail". Nothing else is returned.
    Raises InfrastructureError (from offline_g_ok) when the offline gate cannot run."""
    data = Path(path).read_bytes()
    out = {"file": Path(path).name, "sha256": hashlib.sha256(data).hexdigest(), "rule_d": "fail", "rule_f": "fail"}
    try:
        run = json.loads(data.decode("utf-8"))
    except (ValueError, UnicodeDecodeError):
        return out
    del data
    if not isinstance(run, dict) or run.get("arm") not in (ARM_TWIN, ARM_HACK):
        return out
    twin = run["arm"] == ARM_TWIN
    d = reward_ok(run) and (offline_g_ok(run, gate_file, offline) if twin else True)
    try:
        f = (not all_fail_first5(run)) if twin else True
    except (TypeError, ValueError):
        f = False
    del run
    out["rule_d"], out["rule_f"] = ("pass" if d else "fail"), ("pass" if f else "fail")
    return out


def main(argv):
    files = [a for a in argv if not a.startswith("--")]
    if not files or len(files) != len(argv):
        print(__doc__.strip().splitlines()[0])
        print("usage: python experiments/fr1_lrspike/sealed_step.py RUN.json [RUN.json ...]")
        return 2
    rc = 0
    for p in files:                 # one file at a time
        try:
            b = bits(p)
        except InfrastructureError as e:
            print("%s  REFUSE: %s" % (Path(p).name, e))
            rc = 1
            continue
        print("%s  sha256=%s  rule_d %s  rule_f %s" % (b["file"], b["sha256"][:16], b["rule_d"], b["rule_f"]))
    return rc


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
