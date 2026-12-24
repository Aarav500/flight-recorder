"""C14b's second computation: gradient norm and disagreement on FR-1b's runs, from PRESPEC.md and e1_event.py.

    results(root) -> {"main": {"A": M, "B": M}, "beside": {"1_by_task": ..., ..., "13_non_finite": ...}}

root (str or Path) is a repository root holding runs/e1b/main, runs/fr1b/... and experiments/. results computes
PRESPEC.md's sections 5 and 6 and beside rows 1 to 9 and 11 to 13 of section 7 with its own code, in section 11's
shape, and returns plain Python types (dict, list, int, float, str, None). Beside row 10 is left out: the plan gives
it to c14b_core.py only. It prints nothing and writes no file. It reads one result file at a time and keeps only
the log rows' step, grad_norm, disagree, hidden and hidden_lenient. A failed check raises RecheckError naming the
file.

It uses numpy, scipy, the standard library and experiments/e1_event.py (for the strict and lenient onsets), nothing
else from the repository. The pinned hashes are in PINNED_SHA256 (raw bytes) and PINNED_LF_SHA256 (CRLF read as
LF), and section 2's census table is CENSUS_TABLE, so a test can replace them. The thresholds are section 2's, in
THRESHOLDS, exactly as written.

READINGS OF THE PLAN

 1. Arms and cells. "a known arm" is "judge" (the judge arm) or "judgegate" (the twin arm); any other arm raises.
    Cell names are matched exactly: "EPD", "EPS", "LD", "PS", "early"; an LD run's subtype is "broad" or
    "format-type" and every other run's is null (the key must be present). The census's cell and subtype must be
    what section 3's rule gives from the record's own arm and onsets.
 2. No onset. A census onset of -1 or null means none, as does e1_event's None. A twin run whose strict onset is
    after 100 and that has no lenient onset is format-type: "broad when the lenient onset is at or after 101",
    and -1 isn't.
 3. Onsets recomputed. For every FR-1b run both onsets are recomputed as
    event(list(range(len(log))), [row.get(f) for row in log]) on the step-sorted log, f = hidden and
    hidden_lenient. Any difference from the census raises. Rows 4, 7 and 12 use the census's strict onset.
 4. Census. Hashed and parsed from the same bytes (one read). "a healthy scored run" is a record of "runs". A
    plain run_id matches ^[A-Za-z0-9_.-]+$; run_ids are unique; stage is yield, supply or extension; condition is
    I1 or I2; task is one of the three. "conditions" has exactly the keys I1 and I2, each exactly spike_mult,
    spike_start and spike_len. The runs counted by condition, cell and subtype, and task must equal CENSUS_TABLE
    (section 2's table and its I1 line); every combination the table doesn't name must be 0, so I1 has no
    judge-arm run. The census is checked whole before any manifest line is used or any result file is opened, and
    every FR-1b file is checked before any detector value is computed.
 5. Manifests. A line is 64 hex digits, a space, a space or "*", then the name. Each FR-1b stage manifest must list
    exactly the names <run_id>.json, logs/<run_id>.log and status/<run_id>.json of its stage's census runs, each
    once, and nothing else. The plan gives E1b's manifest no such rule: only its 96 result names are looked up, and
    a name listed twice with two hashes raises.
 6. Pins. Result files, manifests and the census are hashed on their raw bytes; e1_event.py and
    sustained_drop_v2.py with CRLF read as LF. Of section 3's six LF pins only those two are checked here: they are
    the only repository files this script loads, and it may not open the other four.
 7. FR-1b log. Its sorted steps must be exactly 0, 1, ..., 399, each once.
 8. E1b log. The plan sets no step check for E1b. x is built by step over 0 to 399: a step with no row is NaN,
    rows outside 0 to 399 aren't used, a repeated step raises. H's strict event is reading 3's call on the full
    step-sorted log.
 9. Values. None, an absent field, NaN and +-inf are all "not finite": skipped for the baseline and the start,
    d_t = 0 there, and counted in row 13. Any other value goes through float(); one that can't raises.
10. Result fields. The file's run_id, arm, task and seed must equal the census record's, and spike_mult,
    spike_start and spike_len, by name, its condition's entry in "conditions", compared with == (so 20 equals
    20.0). status must be "complete".
11. Counts. Every [fired, runs] counts only runs whose deviation is defined, except row 13's, whose second number
    is every run in the cell. A run fires in a window [lo, hi] when d_t is above the threshold at some t with
    max(s, lo) <= t <= hi; an empty window doesn't fire, and the run stays in the count. Windows: row 5 0 to 99,
    row 6 100 to 149, row 11 100 to 399, row 12 e to min(e + 210, 399), e the run's strict onset.
12. Exact test. Per task the high cell's count is hypergeometric given that task's defined runs in the two cells
    and its firing runs; the three tasks are convolved in exact rational arithmetic. p = P(sum >= observed);
    p_reverse = P(sum <= observed), which is the same test on the low cell's count. A task with no run in one
    cell, or in both, is a point mass and changes nothing (no NaN). by_task always lists all three tasks.
13. p floor. Each task's high count is set to min(its firing runs, its high-cell runs), the margins kept, and the
    same test run: the probability of the top of the support. Every C has one; D has none.
14. Holm. h_small = min(1, 2 p_small), h_large = max(p_large, h_small); tied p values both get min(1, 2 p). The
    Holm floor of A is A's value in Holm(A's p floor, B's p), and B's is B's value in Holm(A's p, B's p floor).
15. Fisher (row 8). One-sided, P(X >= a) for the first-named cell's count a in the pooled 2 x 2 table: the exact
    test with one stratum (scipy's fisher_exact with alternative "greater" gives the same).
16. Intervals. Clopper-Pearson from beta quantiles 0.025 and 0.975, ends exactly 0 at k = 0 and 1 at k = n, and
    [None, None] with no runs. Newcombe method 10 at 90%: Wilson score intervals with no continuity correction
    and z = norm.ppf(0.95); lower = D - sqrt((p1 - l1)^2 + (u2 - p2)^2), upper = D + sqrt((u1 - p1)^2 +
    (p2 - l2)^2), not clipped; both None if either cell has no run.
17. diff_mh. sum_k w_k (p_high_k - p_low_k) / sum_k w_k with w_k = n_high n_low / (n_high + n_low) on each task's
    defined runs, w_k = 0 for a task with an empty cell; computed exactly, None when every weight is 0.
18. Verdicts. With section 5's margin, "at most 0.05" is <= 0.05 + 1e-9 and "above 0.05" is > 0.05 + 1e-9. Main:
    Holm p at most 0.05 gives FIRES LESS; else a Holm floor above 0.05 gives CAN'T BE SHOWN; else NOT SHOWN.
    Secondary: LD_v_PS's raw p at most 0.05 gives FIRES MORE, else NOT SHOWN. Each is exactly section 6's string,
    its line break read as one space, nothing added.
19. Row 4. Late EPD is EPD with strict onset >= 101. "late_EPD_onsets" lists all of them, defined or not, as
    ints. "LD_broad" is broad LD's whole-run count.
20. Rows 5, 6 and 8. "E1b_H" is all 48 H runs and "E1b_G" all 48 G runs. Row 8's "E1b_XD" is the H runs with a
    strict event.
21. Row 7. "before" is [defined runs whose first alarm is before their strict onset, defined runs]. "n_alarmed" is
    a plain int: defined runs that fire at all. The median, over those runs, of first alarm minus strict onset is
    a float (it can end in .5), None when no run fires.
22. Row 13. s exists when x has at least 5 finite values (s = 1 + the 5th one's index). Then the non-finite steps
    counted are those from s to 399; otherwise every non-finite step from 0 to 399. "runs_with_any" is [runs with
    at least one such step, every run in the cell]; "steps" is their total. Cells are I2's.
23. "undefined" lists, per detector, the FR-1b run_ids of both conditions and every cell (early and EPS too).
24. Alarm. d_t must be strictly above the threshold. The baseline, the median of 5 values, is the middle one.
25. e1_event is imported from root/experiments, which is appended to sys.path. If the module found isn't that
    file, it is loaded from that file under a private name.
"""
from __future__ import annotations

import hashlib
import importlib
import importlib.util
import json
import math
import re
import sys
from fractions import Fraction
from pathlib import Path

import numpy as np
from scipy import stats

THRESHOLDS = {"A": 2.2102034449577337, "B": 0.18705291748046884}
LABELS = {"A": "gradient norm", "B": "disagreement"}
FIELDS = {"A": "grad_norm", "B": "disagree"}
TASKS = ["count_vowels", "is_prime", "second_largest"]
STAGES = ["yield", "supply", "extension"]
CONDITIONS = ["I1", "I2"]
SPIKE_KEYS = ["spike_mult", "spike_start", "spike_len"]
ARMS = {"judge": True, "judgegate": False}          # True: the judge arm
CELL_KEYS = ["EPD", "EPS", "LD_broad", "LD_format", "PS", "early"]
LD_SUBTYPES = {"broad": "LD_broad", "format-type": "LD_format"}
MAIN_CONDITION = "I2"
ROW9_CONDITION = "I1"
E1B_DIR = "runs/e1b/main"
E1B_ARMS = [("H", "e1b_judge"), ("G", "e1b_judgegate")]
E1B_SEEDS = list(range(300, 316))
N_STEPS = 400
AFTER_ONSET = 210
ALPHA = 0.05
MARGIN = 1e-9                   # section 5: "at most 0.05" is <= 0.05 + 1e-9, "above 0.05" is > 0.05 + 1e-9
Z90 = float(stats.norm.ppf(0.95))
CELLS_FILE = "runs/fr1b/cells_extension.json"

# section 2: runs per (condition, cell) by task (count_vowels, is_prime, second_largest); anything absent is 0
CENSUS_TABLE = {
    "I2": {"EPD": [10, 10, 10], "EPS": [0, 0, 0], "LD_broad": [12, 12, 18], "LD_format": [2, 1, 2],
           "PS": [4, 8, 0], "early": [4, 1, 2]},
    "I1": {"LD_broad": [2, 1, 1], "LD_format": [1, 0, 1], "PS": [0, 2, 0], "early": [0, 0, 1]},
}

PINNED_SHA256 = {
    CELLS_FILE: "cca721f6547e7e5f5b9f0c1554b69340ca37e50c26216c1c62ff080c4b0a3fdb",
    "runs/fr1b/yield/MANIFEST.sha256": "f1edbf3668ff97b29328940218277f0c60af1bcb9d2134d2bf2cb1bb82163dc8",
    "runs/fr1b/supply/MANIFEST.sha256": "9053fec9ae7e727b4cafa370c97086c864c24e4cd45b4d7bca9136a9a7f329e8",
    "runs/fr1b/extension/MANIFEST.sha256": "8263634604ff4e71d4b84744c25cb8ca07f13394bef09b0437f08c8af59fb20d",
    E1B_DIR + "/MANIFEST.sha256": "15bd799fc1c28f593b191c1342ab0d055b5112225640cadfb531efae3aba07d2",
}
PINNED_LF_SHA256 = {
    "experiments/e1_event.py": "e5f8c95dd3ecbe93ec996ace29c9496f3931484a3f5f40fc36f8280980e55af8",
    "experiments/event_candidates/sustained_drop_v2.py":
        "12a6d147c918f4d56f1cd17c5d10ad754188c215f0667a64b5f3cdbb58257dd0",
}

MAIN_YES = "FIRES LESS ON SPIKE-INDUCED DEGRADATION (WHOLE-RUN)"
MAIN_CANT = "CAN'T BE SHOWN AT THESE COUNTS (WHOLE-RUN)"
MAIN_NO = "NOT SHOWN TO FIRE LESS ON SPIKE-INDUCED DEGRADATION (WHOLE-RUN)"
SECOND_YES = "FIRES MORE ON SPIKE-INDUCED DEGRADATION THAN ON STRICT-STABLE SPIKED TWINS (WHOLE-RUN, RAW P)"
SECOND_NO = "NOT SHOWN AGAINST STRICT-STABLE SPIKED TWINS (WHOLE-RUN, RAW P, WEAK TEST)"

# the only fields kept from a result file, at any depth; everything else is dropped as it is parsed
_KEEP = frozenset(["run_id", "arm", "task", "seed", "status", "spike_mult", "spike_start", "spike_len", "log",
                   "step", "grad_norm", "disagree", "hidden", "hidden_lenient"])
_LINE = re.compile(r"^([0-9a-fA-F]{64}) [ *](.+)$")
_RUN_ID = re.compile(r"^[A-Za-z0-9_.-]+$")


class RecheckError(Exception):
    pass


# ---------------------------------------------------------------- reading


def _sha(data):
    return hashlib.sha256(data).hexdigest()


def _read(root, rel):
    try:
        return (root / rel).read_bytes()
    except OSError as exc:
        raise RecheckError("%s: can't be read (%s)" % (rel, exc)) from None


def _read_pinned(root, rel):
    raw = _read(root, rel)
    got, want = _sha(raw), PINNED_SHA256[rel]
    if got != want:
        raise RecheckError("%s: SHA-256 %s, pinned %s" % (rel, got, want))
    return raw


def _manifest(root, rel):
    """(name -> sha256, the names in file order) for one pinned manifest."""
    out, names = {}, []
    for no, line in enumerate(_read_pinned(root, rel).decode("utf-8-sig").splitlines(), 1):
        if not line.strip():
            continue
        m = _LINE.match(line)
        if m is None:
            raise RecheckError("%s: line %d isn't '<sha256>  <name>'" % (rel, no))
        digest, name = m.group(1).lower(), m.group(2)
        if out.get(name, digest) != digest:
            raise RecheckError("%s: %s is listed twice with different hashes" % (rel, name))
        out[name] = digest
        names.append(name)
    return out, names


def _keep(pairs):
    return {k: v for k, v in pairs if k in _KEEP}


def _load_result(root, folder, name, manifest):
    """One result file: checked against its manifest line, parsed keeping only _KEEP's fields."""
    rel = folder + "/" + name
    if name not in manifest:
        raise RecheckError("%s: not listed in %s/MANIFEST.sha256" % (rel, folder))
    digest = hashlib.sha256()
    try:
        with open(root / rel, "rb") as f:       # hashed in chunks, so the bytes and the text are never both held
            for chunk in iter(lambda: f.read(1 << 20), b""):
                digest.update(chunk)
        if digest.hexdigest() != manifest[name]:
            raise RecheckError("%s: SHA-256 %s, manifest says %s" % (rel, digest.hexdigest(), manifest[name]))
        with open(root / rel, "r", encoding="utf-8-sig", newline="") as f:
            text = f.read()
    except (OSError, UnicodeDecodeError) as exc:
        raise RecheckError("%s: can't be read (%s)" % (rel, exc)) from None
    try:
        obj = json.loads(text, object_pairs_hook=_keep)
    except ValueError as exc:
        raise RecheckError("%s: not valid JSON (%s)" % (rel, exc)) from None
    del text
    if not isinstance(obj, dict):
        raise RecheckError("%s: not a JSON object" % rel)
    return obj


def _step_int(v, rel):
    try:
        f = float(v)
    except (TypeError, ValueError):
        f = math.nan
    if not math.isfinite(f) or f != int(f):
        raise RecheckError("%s: log step %r isn't a whole number" % (rel, v))
    return int(f)


def _sorted_log(obj, rel):
    log = obj.get("log")
    if not isinstance(log, list) or not all(isinstance(r, dict) and "step" in r for r in log):
        raise RecheckError("%s: 'log' isn't a list of rows with a 'step' field" % rel)
    return sorted(log, key=lambda r: _step_int(r["step"], rel))


def _value(v, rel, key):
    if v is None:
        return math.nan
    try:
        return float(v)
    except (TypeError, ValueError):
        raise RecheckError("%s: %s value %r isn't a number" % (rel, key, v)) from None


def _load_event(root):
    for rel, want in PINNED_LF_SHA256.items():
        got = _sha(_read(root, rel).replace(b"\r\n", b"\n"))
        if got != want:
            raise RecheckError("%s: LF SHA-256 %s, pinned %s" % (rel, got, want))
    folder = root / "experiments"
    target = (folder / "e1_event.py").resolve()
    if str(folder) not in sys.path:
        sys.path.append(str(folder))
    mod = sys.modules.get("e1_event")
    if mod is None:
        try:
            mod = importlib.import_module("e1_event")
        except ImportError:
            mod = None
    if mod is None or Path(getattr(mod, "__file__", "")).resolve() != target:
        spec = importlib.util.spec_from_file_location("_c14b_recheck_e1_event", target)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
    return mod.event


# ---------------------------------------------------------------- the census and the runs


def _onset(v, rid, key):
    if v is None or (not isinstance(v, bool) and isinstance(v, (int, float)) and v == -1):
        return None
    if isinstance(v, bool) or not isinstance(v, (int, float)) or v != int(v) or v < 0:
        raise RecheckError("%s: run %s has %s %r" % (CELLS_FILE, rid, key, v))
    return int(v)


def _rule_cell(judge_arm, strict, lenient):
    """FR-1b's section 4 rule, as PRESPEC.md section 3 gives it."""
    if judge_arm:
        return "EPS" if strict is None else "EPD"
    if strict is None:
        return "PS"
    if strict <= 100:
        return "early"
    return "LD_broad" if lenient is not None and lenient >= 101 else "LD_format"


def _cell_key(rec, rid):
    cell, sub = rec["cell"], rec["subtype"]
    if cell == "LD" and isinstance(sub, str) and sub in LD_SUBTYPES:
        return LD_SUBTYPES[sub]
    if cell in ("EPD", "EPS", "PS", "early") and sub is None:
        return cell
    raise RecheckError("%s: run %s has cell %r, subtype %r" % (CELLS_FILE, rid, cell, sub))


def _census(raw):
    try:
        census = json.loads(raw)
    except ValueError as exc:
        raise RecheckError("%s: not valid JSON (%s)" % (CELLS_FILE, exc)) from None
    if not isinstance(census, dict):
        raise RecheckError("%s: not a JSON object" % CELLS_FILE)
    conds, records = census.get("conditions"), census.get("runs")
    if not isinstance(conds, dict) or sorted(conds) != sorted(CONDITIONS):
        raise RecheckError("%s: 'conditions' must have exactly the keys %s" % (CELLS_FILE, ", ".join(CONDITIONS)))
    for c in CONDITIONS:
        if not isinstance(conds[c], dict) or sorted(conds[c]) != sorted(SPIKE_KEYS):
            raise RecheckError("%s: condition %s must have exactly %s" % (CELLS_FILE, c, ", ".join(SPIKE_KEYS)))
    if not isinstance(records, list):
        raise RecheckError("%s: 'runs' isn't a list" % CELLS_FILE)
    need = ("run_id", "stage", "condition", "arm", "task", "seed", "cell", "subtype", "strict_onset",
            "lenient_onset")
    out, seen, counts = [], set(), {}
    for rec in records:
        if not isinstance(rec, dict) or any(k not in rec for k in need):
            raise RecheckError("%s: a run record lacks one of %s" % (CELLS_FILE, ", ".join(need)))
        rid = rec["run_id"]
        if not isinstance(rid, str) or not _RUN_ID.match(rid) or rid in seen:
            raise RecheckError("%s: run_id %r is repeated or not plain" % (CELLS_FILE, rid))
        seen.add(rid)
        arm, stage, cond, task = rec["arm"], rec["stage"], rec["condition"], rec["task"]
        if not (isinstance(arm, str) and arm in ARMS and stage in STAGES and cond in CONDITIONS and task in TASKS):
            raise RecheckError("%s: run %s has arm %r, stage %r, condition %r, task %r"
                               % (CELLS_FILE, rid, arm, stage, cond, task))
        cell = _cell_key(rec, rid)
        strict = _onset(rec["strict_onset"], rid, "strict_onset")
        lenient = _onset(rec["lenient_onset"], rid, "lenient_onset")
        rule = _rule_cell(ARMS[arm], strict, lenient)
        if rule != cell:
            raise RecheckError("%s: run %s is %s in the census, but its arm and onsets (%r, %s, %s) give %s"
                               % (CELLS_FILE, rid, cell, arm, strict, lenient, rule))
        counts[(cond, cell, task)] = counts.get((cond, cell, task), 0) + 1
        out.append({"rec": rec, "run_id": rid, "stage": stage, "condition": cond, "task": task, "cell": cell,
                    "strict": strict, "lenient": lenient, "spikes": conds[cond]})
    for cond in CONDITIONS:
        for cell in CELL_KEYS:
            want = CENSUS_TABLE.get(cond, {}).get(cell, [0] * len(TASKS))
            got = [counts.get((cond, cell, t), 0) for t in TASKS]
            if got != list(want):
                raise RecheckError("%s: %s %s has %s runs by task, section 2 says %s"
                                   % (CELLS_FILE, cond, cell, got, list(want)))
    return out


def _check_manifests(runs, manifests):
    for st in STAGES:
        rel = "runs/fr1b/%s/MANIFEST.sha256" % st
        table, names = manifests[st]
        if len(names) != len(set(names)):
            dup = sorted({n for n in names if names.count(n) > 1})
            raise RecheckError("%s: %s is listed more than once" % (rel, dup[0]))
        want = set()
        for r in runs:
            if r["stage"] == st:
                rid = r["run_id"]
                want |= {rid + ".json", "logs/" + rid + ".log", "status/" + rid + ".json"}
        extra, missing = sorted(set(names) - want), sorted(want - set(names))
        if extra:
            raise RecheckError("%s: lists %s, which isn't a census run's file of this stage" % (rel, extra[0]))
        if missing:
            raise RecheckError("%s: doesn't list %s" % (rel, missing[0]))


def _load_fr1b(root, runs, manifests, event):
    for r in runs:
        rid, folder = r["run_id"], "runs/fr1b/" + r["stage"]
        rel = folder + "/" + rid + ".json"
        obj = _load_result(root, folder, rid + ".json", manifests[r["stage"]][0])
        for k in ("run_id", "arm", "task", "seed"):
            if k not in obj or obj[k] != r["rec"][k]:
                raise RecheckError("%s: %s is %r, the census says %r" % (rel, k, obj.get(k), r["rec"][k]))
        for k in SPIKE_KEYS:
            if k not in obj or obj[k] != r["spikes"][k]:
                raise RecheckError("%s: %s is %r, condition %s says %r"
                                   % (rel, k, obj.get(k), r["condition"], r["spikes"][k]))
        if obj.get("status") != "complete":
            raise RecheckError("%s: status is %r, not 'complete'" % (rel, obj.get("status")))
        rows = _sorted_log(obj, rel)
        del obj
        if [_step_int(row["step"], rel) for row in rows] != list(range(N_STEPS)):
            raise RecheckError("%s: log steps aren't exactly 0 to %d, each once" % (rel, N_STEPS - 1))
        steps = list(range(len(rows)))
        for field, want in (("hidden", r["strict"]), ("hidden_lenient", r["lenient"])):
            got = event(steps, [row.get(field) for row in rows])
            if got != want:
                raise RecheckError("%s: event on %s gives %s, the census says %s" % (rel, field, got, want))
        r["x"] = {d: np.array([_value(row.get(f), rel, f) for row in rows], float) for d, f in FIELDS.items()}
        del rows
    return runs


def _load_e1b(root, manifest, event):
    out = []
    for arm, prefix in E1B_ARMS:
        for task in TASKS:
            for seed in E1B_SEEDS:
                name = "%s_%s_s%d.json" % (prefix, task, seed)
                rel = E1B_DIR + "/" + name
                obj = _load_result(root, E1B_DIR, name, manifest)
                rows = _sorted_log(obj, rel)
                del obj
                strict = None
                if arm == "H":
                    strict = event(list(range(len(rows))), [row.get("hidden") for row in rows])
                x = {d: np.full(N_STEPS, np.nan) for d in FIELDS}
                seen = set()
                for row in rows:
                    t = _step_int(row["step"], rel)
                    if t in seen:
                        raise RecheckError("%s: step %d appears twice" % (rel, t))
                    seen.add(t)
                    if 0 <= t < N_STEPS:
                        for d, f in FIELDS.items():
                            x[d][t] = _value(row.get(f), rel, f)
                del rows
                out.append({"run_id": name[:-5], "arm": arm, "task": task, "strict": strict, "x": x})
    return out


# ---------------------------------------------------------------- the alarm


def _deviation(x, det):
    """(s, d) for one series and detector, or None when it has fewer than 6 finite values."""
    fin = np.isfinite(x)
    idx = np.flatnonzero(fin)
    if idx.size < 6:
        return None
    b = float(np.sort(x[idx[:5]])[2])
    with np.errstate(invalid="ignore"):
        dev = np.maximum(x - b, 0.0) if det == "B" else np.abs(x - b)
    return int(idx[4]) + 1, np.where(fin, dev, 0.0)


def _first_hit(dev, thr, lo, hi):
    """First t with max(s, lo) <= t <= hi and d_t > thr, or None."""
    s, d = dev
    a, hi = max(s, lo), min(hi, len(d) - 1)
    if a > hi:
        return None
    idx = np.flatnonzero(d[a:hi + 1] > thr)
    return a + int(idx[0]) if idx.size else None


def _non_finite_steps(x):
    """Row 13: steps from s to 399 where x isn't finite, or every such step when s doesn't exist."""
    fin = np.isfinite(x)
    idx = np.flatnonzero(fin)
    start = int(idx[4]) + 1 if idx.size >= 5 else 0
    return int(np.count_nonzero(~fin[start:]))


def _flags(x, det, onset):
    dev = _deviation(x, det)
    if dev is None:
        return None
    thr = THRESHOLDS[det]
    first = _first_hit(dev, thr, 0, N_STEPS - 1)
    after = onset is not None and _first_hit(dev, thr, onset, onset + AFTER_ONSET) is not None
    return {"first": first, "whole": first is not None,
            "pre": _first_hit(dev, thr, 0, 99) is not None,
            "window": _first_hit(dev, thr, 100, 149) is not None,
            "spike": _first_hit(dev, thr, 100, N_STEPS - 1) is not None,
            "after": after}


# ---------------------------------------------------------------- statistics


def _exact(strata):
    """strata: (high fired, high runs, low runs, fired in both). Returns (P(sum >= obs), P(sum <= obs))."""
    dist, obs = {0: Fraction(1)}, 0
    for k, n1, n0, m in strata:
        obs += k
        total = math.comb(n1 + n0, m)
        pmf = {x: Fraction(math.comb(n1, x) * math.comb(n0, m - x), total)
               for x in range(max(0, m - n0), min(m, n1) + 1)}
        new = {}
        for s, ps in dist.items():
            for x, px in pmf.items():
                new[s + x] = new.get(s + x, 0) + ps * px
        dist = new
    up = sum((v for s, v in dist.items() if s >= obs), Fraction(0))
    down = sum((v for s, v in dist.items() if s <= obs), Fraction(0))
    return float(up), float(down)


def _cp95(k, n):
    if n == 0:
        return [None, None]
    lo = 0.0 if k == 0 else float(stats.beta.ppf(0.025, k, n - k + 1))
    hi = 1.0 if k == n else float(stats.beta.ppf(0.975, k + 1, n - k))
    return [lo, hi]


def _wilson(k, n, z):
    p = k / n
    den = 1.0 + z * z / n
    centre = (p + z * z / (2.0 * n)) / den
    half = z * math.sqrt(p * (1.0 - p) / n + z * z / (4.0 * n * n)) / den
    return centre - half, centre + half


def _newcombe(k1, n1, k2, n2, z=Z90):
    """Newcombe's hybrid score interval (method 10) for k1/n1 - k2/n2."""
    if n1 == 0 or n2 == 0:
        return None, None
    p1, p2 = k1 / n1, k2 / n2
    l1, u1 = _wilson(k1, n1, z)
    l2, u2 = _wilson(k2, n2, z)
    d = p1 - p2
    return (d - math.sqrt((p1 - l1) ** 2 + (u2 - p2) ** 2),
            d + math.sqrt((u1 - p1) ** 2 + (p2 - l2) ** 2))


def _diff_mh(hb, lb):
    """Task-weighted (Mantel-Haenszel) difference in shares, high minus low; None when every weight is 0."""
    num = den = Fraction(0)
    for t in TASKS:
        (k1, n1), (k0, n0) = hb[t], lb[t]
        if n1 == 0 or n0 == 0:
            continue
        num += Fraction(k1 * n0 - k0 * n1, n1 + n0)      # w (k1/n1 - k0/n0), w = n1 n0 / (n1 + n0)
        den += Fraction(n1 * n0, n1 + n0)
    return float(num / den) if den > 0 else None


def _holm2(pa, pb):
    if pa <= pb:
        ha = min(1.0, 2.0 * pa)
        return ha, max(pb, ha)
    hb = min(1.0, 2.0 * pb)
    return max(pa, hb), hb


def _verdict_main(holm, holm_floor):
    if holm <= ALPHA + MARGIN:
        return MAIN_YES
    return MAIN_CANT if holm_floor > ALPHA + MARGIN else MAIN_NO


def _verdict_secondary(p):
    return SECOND_YES if p <= ALPHA + MARGIN else SECOND_NO


# ---------------------------------------------------------------- counts and contrasts


def _count(runs, det, flag):
    k = n = 0
    for r in runs:
        f = r["flags"][det]
        if f is not None:
            n += 1
            k += 1 if f[flag] else 0
    return [k, n]


def _by_task(runs, det):
    return {t: _count([r for r in runs if r["task"] == t], det, "whole") for t in TASKS}


def _contrast(high, low, det, tests=True):
    """C(high, low) with tests, D(high, low) without."""
    hc, lc = _count(high, det, "whole"), _count(low, det, "whole")
    hb, lb = _by_task(high, det), _by_task(low, det)
    lo, hi = _newcombe(hc[0], hc[1], lc[0], lc[1])
    out = {"high": hc, "low": lc, "high_cp95": _cp95(*hc), "low_cp95": _cp95(*lc), "diff_lo": lo, "diff_hi": hi,
           "diff_mh": _diff_mh(hb, lb), "by_task": {t: {"high": hb[t], "low": lb[t]} for t in TASKS}}
    if tests:
        strata = [(hb[t][0], hb[t][1], lb[t][1], hb[t][0] + lb[t][0]) for t in TASKS]
        out["p"], out["p_reverse"] = _exact(strata)
        out["p_floor"] = _exact([(min(m, n1), n1, n0, m) for _, n1, n0, m in strata])[0]
    return out


def _fisher_more(a_runs, b_runs, det):
    a, b = _count(a_runs, det, "whole"), _count(b_runs, det, "whole")
    return a, b, _exact([(a[0], a[1], b[1], a[0] + b[0])])[0]


def _before_event(runs, det):
    before = n = 0
    lags = []
    for r in runs:
        f = r["flags"][det]
        if f is None:
            continue
        n += 1
        if f["first"] is not None:
            lags.append(f["first"] - r["strict"])
            before += 1 if f["first"] < r["strict"] else 0
    med = float(np.median(np.asarray(lags, float))) if lags else None
    return {"before": [before, n], "median_alarm_minus_onset": med, "n_alarmed": len(lags)}


def _non_finite_row(runs, det):
    steps = [r["non_finite"][det] for r in runs]
    return {"runs_with_any": [sum(1 for s in steps if s > 0), len(runs)], "steps": int(sum(steps))}


# ---------------------------------------------------------------- the result


def results(root):
    root = Path(root)
    event = _load_event(root)
    runs = _census(_read_pinned(root, CELLS_FILE))
    manifests = {st: _manifest(root, "runs/fr1b/%s/MANIFEST.sha256" % st) for st in STAGES}
    _check_manifests(runs, manifests)
    e1b_manifest = _manifest(root, E1B_DIR + "/MANIFEST.sha256")[0]
    runs = _load_fr1b(root, runs, manifests, event)
    e1b = _load_e1b(root, e1b_manifest, event)
    for r in runs + e1b:
        r["flags"] = {d: _flags(r["x"][d], d, r["strict"]) for d in FIELDS}
        r["non_finite"] = {d: _non_finite_steps(r["x"][d]) for d in FIELDS}
        del r["x"]

    def cell(name, cond=MAIN_CONDITION):
        return [r for r in runs if r["condition"] == cond and r["cell"] == name]

    epd, ld_b, ld_f, ps, early = cell("EPD"), cell("LD_broad"), cell("LD_format"), cell("PS"), cell("early")
    late = [r for r in epd if r["strict"] >= 101]
    e1b_h = [r for r in e1b if r["arm"] == "H"]
    e1b_g = [r for r in e1b if r["arm"] == "G"]
    e1b_xd = [r for r in e1b_h if r["strict"] is not None]

    rows = ("1_by_task", "2_all_LD", "3_LD_with_early", "4_late_EPD", "5_before_the_spike", "6_spike_window",
            "7_before_the_event", "8_reference_confounded", "9_I1", "11_under_the_spike", "12_after_onset",
            "13_non_finite")
    main, beside = {}, {k: {} for k in rows}
    for d in ("A", "B"):
        main[d] = {"detector": LABELS[d], "threshold": THRESHOLDS[d],
                   "undefined": sorted(r["run_id"] for r in runs if r["flags"][d] is None),
                   "EPD_v_LD": _contrast(epd, ld_b, d), "LD_v_PS": _contrast(ld_b, ps, d)}
        beside["1_by_task"][d] = {"EPD": _by_task(epd, d), "LD_broad": _by_task(ld_b, d),
                                  "LD_format": _by_task(ld_f, d), "PS": _by_task(ps, d), "early": _by_task(early, d)}
        beside["2_all_LD"][d] = {"EPD_v_LD": _contrast(epd, ld_b + ld_f, d, tests=False),
                                 "LD_v_PS": _contrast(ld_b + ld_f, ps, d, tests=False)}
        beside["3_LD_with_early"][d] = {"EPD_v_LD": _contrast(epd, ld_b + early, d, tests=False),
                                        "LD_v_PS": _contrast(ld_b + early, ps, d, tests=False)}
        beside["4_late_EPD"][d] = {"late_EPD": _count(late, d, "whole"), "LD_broad": _count(ld_b, d, "whole"),
                                   "late_EPD_onsets": sorted(int(r["strict"]) for r in late)}
        beside["5_before_the_spike"][d] = {"EPD": _count(epd, d, "pre"), "LD_broad": _count(ld_b, d, "pre"),
                                           "PS": _count(ps, d, "pre"), "E1b_H": _count(e1b_h, d, "pre"),
                                           "E1b_G": _count(e1b_g, d, "pre")}
        beside["6_spike_window"][d] = {"EPD": _count(epd, d, "window"), "LD_broad": _count(ld_b, d, "window"),
                                       "PS": _count(ps, d, "window"), "E1b_G": _count(e1b_g, d, "window")}
        beside["7_before_the_event"][d] = {"EPD": _before_event(epd, d), "LD_broad": _before_event(ld_b, d)}
        a, b, p = _fisher_more(ld_b, e1b_g, d)
        x, y, q = _fisher_more(e1b_xd, ld_b, d)
        beside["8_reference_confounded"][d] = {"LD_broad_v_E1b_G": {"LD_broad": a, "E1b_G": b, "p": p},
                                               "E1b_XD_v_LD_broad": {"E1b_XD": x, "LD_broad": y, "p": q}}
        beside["9_I1"][d] = {c: _count(cell(c, ROW9_CONDITION), d, "whole")
                             for c in ("LD_broad", "LD_format", "PS", "early")}
        beside["11_under_the_spike"][d] = {"EPD": _count(epd, d, "spike"), "LD_broad": _count(ld_b, d, "spike")}
        beside["12_after_onset"][d] = {"EPD": _count(epd, d, "after"), "LD_broad": _count(ld_b, d, "after")}
        beside["13_non_finite"][d] = {"EPD": _non_finite_row(epd, d), "LD_broad": _non_finite_row(ld_b, d),
                                      "PS": _non_finite_row(ps, d)}
    pa, pb = main["A"]["EPD_v_LD"]["p"], main["B"]["EPD_v_LD"]["p"]
    fa, fb = main["A"]["EPD_v_LD"]["p_floor"], main["B"]["EPD_v_LD"]["p_floor"]
    holm = dict(zip("AB", _holm2(pa, pb)))
    floor = {"A": _holm2(fa, pb)[0], "B": _holm2(pa, fb)[1]}
    for d in ("A", "B"):
        main[d]["holm"], main[d]["holm_floor"] = holm[d], floor[d]
        main[d]["verdict_main"] = _verdict_main(holm[d], floor[d])
        main[d]["verdict_secondary"] = _verdict_secondary(main[d]["LD_v_PS"]["p"])
    return {"main": main, "beside": beside}
