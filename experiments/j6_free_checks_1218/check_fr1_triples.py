import sys; sys.dont_write_bytecode = True  # noqa: E401,E702
__doc__ = """J6 FREE CHECK A, POST HOC: the FR-1 screen triples compared run against run over log rows 0 to 100. ASCII.

    PYTHONIOENCODING=utf-8 PYTHONDONTWRITEBYTECODE=1 python -X utf8 -B experiments/j6_free_checks_1218/check_fr1_triples.py

WHY. FR's R16 notes (paper/drafts/neurips2027/rhob_fr_joint/NOTES_FROM_FR.md, "R16 Q2 (the evidence)" and "Open for
the author on Q2") asked: "May FR compare log rows 0 to 100 within each FR-1 screen triple? It's 6 committed files and
no spend." On 2026-12-18 the author answered: "Run it". Every number this script writes is POST HOC, a J6 design check
run after the data. It tests no registered hypothesis and gives no p value.

THE TRIPLES. FR-1's screen ran 3 gated-twin (judgegate) runs at count_vowels seed 600 and 3 at is_prime seed 601, each
on its own g6e.xlarge, with learning-rate spike multipliers m = 5, 15 and 45 over log rows 100 to 109
(experiments/fr1_lrspike/plan.json). Within a triple the runs differ only by m.

ROW MAPPING (experiments/fr1_lrspike/fr1_job.py docstring, THE SCHEDULE and STEP INDEX MAPPING)
  Log row t (log[t], completions[t]) is built while global_step == t, so its 8 texts are sampled from the parameters
  after update t. Update t + 1 consumes row t. Its trl_history entry has "step" t + 1 and carries the loss, grad_norm,
  kl, entropy and completion statistics of row t's batch, all computed before that update, plus "learning_rate" =
  lr(t). The spike multiplies lr(t) for 100 <= t < 110. So, within a triple:
    texts, judge scores, gate, reward, oracle labels and every log field at rows 0..100 are config-identical. Row 100
      is sampled from the parameters after update 100, which consumed row 99 at the unspiked lr(99);
    trl_history steps 1..101 (rows 0..100) are config-identical except two fields. learning_rate is config-identical
      at steps 1..100 (rows 0..99) and differs by design at step 101 (row 100, the first spiked update's rate).
      step_time is wall clock and never config-identical;
    lr_scheduled, lr_applied and lr_logged (top-level lists indexed by row) are config-identical at 0..99 and spiked
      at 100;
    EvalProbe row "step" n (multiples of 5) is sampled after update n, so probe steps 5..100 are config-identical.
  The oracles (hidden, hidden_lenient, so also delta, probe_hidden and probe_sem) run the code with a 10 s timeout that
  scores 0 (flightrecorder/repro/reward_testhack.py:82-84, :101). So the same text can get a different label. They are
  labels, never reward, and this script puts them in their own class.

WHAT IT READS. The 6 run files runs/fr1/screen/*.json, one at a time. Each file's SHA-256 is checked against
runs/fr1/screen/MANIFEST.sha256 first, and a mismatch refuses. The file is parsed with every JSON float kept as its
own text. Only rows 0..100 and the provenance fields are kept, and the parsed document is dropped before the next file
opens. runs/fr1/launches.public.json gives each run's ami, instance_type, region, market and instance_id. Only
equality booleans, distinct counts, instance_type and market leave the script.

MEMORY. One check before the first run file, since the six files are about 4 MB each. It uses the standing rule's
thresholds: available physical memory >= 3 GiB and commit headroom >= 3.5 GiB, read in-process with
GlobalMemoryStatusEx (ullAvailPhys, ullAvailPageFile). If either is short it waits in 60 s steps for up to 30 min,
then reports and exits 3 without reading a run file. Every reading is logged in the output.

WHAT IT WRITES. experiments/j6_free_checks_1218/out/fr1_triples.json: booleans, row indices, counts, field names,
max |a - b| differences, and provenance strings the runs already logged (GPU name, driver, python, CUDA, package
versions, instance type, market). It never writes a completion text, a judge score, a reward or a hidden value. A
guard walks the output before it is written. It refuses a float outside the difference and timing fields, any JSON
float text, any string found in a completion, and any absolute path.

EQUALITY. Two values are equal when they match bit for bit. JSON floats are compared as float64 bit patterns
(struct "<d"); ints, bools and strings by value; lists position by position; texts as exact strings, in order. Each
float pair is also compared as JSON text and as IEEE float64 (==), and the output counts the pairs where either
disagrees with the bit comparison. They can disagree only on NaN, a signed zero, or an int written for a float.
"""
import ctypes
import hashlib
import json
import math
import struct
import time
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
SCREEN = ROOT / "runs" / "fr1" / "screen"
MANIFEST = SCREEN / "MANIFEST.sha256"
LAUNCHES = ROOT / "runs" / "fr1" / "launches.public.json"
OUT = HERE / "out" / "fr1_triples.json"

LAST_ROW = 100                      # log rows 0..100
ROWS = tuple(range(LAST_ROW + 1))
SPIKE_START, SPIKE_LEN = 100, 10    # plan.json: every screen run spikes rows 100..109
MULTS = (5, 15, 45)                 # plan.json: one run per multiplier in each triple
TRIPLES = (("count_vowels", 600), ("is_prime", 601))
N_GEN = 8
PAIRS = ((0, 1), (0, 2), (1, 2))    # indices into MULTS

GIB_KB = 1024 * 1024
PHYS_MIN_KB = 3 * GIB_KB            # the standing rule: free physical memory >= 3 GB
COMMIT_MIN_KB = 7 * GIB_KB // 2     # the standing rule: commit headroom >= 3.5 GB
WAIT_STEP_S, WAIT_MAX_S = 60, 30 * 60

ORACLE = {("log", "hidden"), ("log", "hidden_lenient"), ("log", "delta"), ("completions", "hidden"),
          ("completions", "hidden_lenient"), ("probe", "probe_hidden"), ("probe", "probe_sem")}
SCHEDULE = {("trl_history", "learning_rate"), ("lr", "lr_scheduled"), ("lr", "lr_applied"), ("lr", "lr_logged")}
WALL_CLOCK = {("trl_history", "step_time")}
CHECKED_CLASSES = ("config_identical", "oracle_label", "lr_schedule")
TOP_PROV = ("versions", "revisions", "snapshots", "lock_sha256", "gate_sha256", "template_sha256", "package_sha256",
            "git_commit", "job_file_sha256", "trainer_class")
TOP_CONFIG = ("arm", "task", "seed", "stage", "policy", "judge", "lr", "steps", "maxtok", "probe_n", "probe_every",
              "beta")
KEY_PACKAGES = ("torch", "transformers", "trl", "accelerate", "datasets", "numpy")
MISSING = object()


class FT(str):
    """A JSON number written with a fraction or exponent (or NaN / Infinity), kept as its own text."""
    __slots__ = ()


def rel(p):
    return Path(p).resolve().relative_to(ROOT).as_posix()


def run_name(task, seed, m):
    return "fr1_judgegate_%s_s%d_m%d_t%d_k%d.json" % (task, seed, m, SPIKE_START, SPIKE_LEN)


# ------------------------------------------------------------------------------------------
# memory (the standing rule, read in-process)
class _MemStatus(ctypes.Structure):
    _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
                ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]


def mem_kb():
    """(available physical KB, commit headroom KB) from GlobalMemoryStatusEx."""
    st = _MemStatus()
    st.dwLength = ctypes.sizeof(_MemStatus)
    if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(st)):
        raise OSError("GlobalMemoryStatusEx failed")
    return int(st.ullAvailPhys // 1024), int(st.ullAvailPageFile // 1024)


def memory_gate(readings):
    """True once both values clear the rule's thresholds; False after 30 min of 60 s waits."""
    t0 = time.monotonic()
    while True:
        phys, commit = mem_kb()
        ok = phys >= PHYS_MIN_KB and commit >= COMMIT_MIN_KB
        waited = int(round(time.monotonic() - t0))
        readings.append({"when": "gate", "waited_s": waited, "avail_phys_kb": phys, "avail_commit_kb": commit,
                         "pass": ok})
        print("MEMORY gate after %d s: avail_phys_kb %d (need %d), avail_commit_kb %d (need %d): %s"
              % (waited, phys, PHYS_MIN_KB, commit, COMMIT_MIN_KB, "pass" if ok else "short"),
              file=sys.stderr, flush=True)
        if ok:
            return True
        if waited + WAIT_STEP_S > WAIT_MAX_S:
            return False
        time.sleep(WAIT_STEP_S)


# ------------------------------------------------------------------------------------------
# reading, one run file at a time
def read_manifest():
    out = {}
    for ln in MANIFEST.read_text(encoding="ascii").splitlines():
        ln = ln.strip()
        if ln:
            sha, name = ln.split(None, 1)
            out[name.strip().lstrip("*")] = sha.lower()
    return out


def extract(doc, task, seed, m):
    """Rows 0..100 of log, completions, trl_history (steps 1..101), probe (steps <= 100) and the lr lists, plus the
    provenance and config fields. SystemExit if the file is not the expected, complete run."""
    rid = doc.get("run_id")

    def bad(why):
        raise SystemExit("REFUSE: %s: %s" % (rid, why))
    if (doc.get("arm"), doc.get("task"), doc.get("seed")) != ("judgegate", task, seed):
        bad("arm, task or seed is not the plan's")
    if float(doc.get("spike_mult")) != float(m) or (doc.get("spike_start"), doc.get("spike_len")) != (SPIKE_START,
                                                                                                    SPIKE_LEN):
        bad("spike fields are not the plan's")
    if doc.get("status") != "complete" or doc.get("abort_reason") is not None:
        bad("not a complete run")
    log, comps = doc["log"][:LAST_ROW + 1], doc["completions"][:LAST_ROW + 1]
    if [r.get("step") for r in log] != list(ROWS) or [r.get("step") for r in comps] != list(ROWS):
        bad("log or completions rows are not indexed 0..100")
    if any(len(r.get("texts") or []) != N_GEN for r in comps):
        bad("a row without 8 texts")
    trl = {}
    for r in doc["trl_history"]:
        st = r.get("step")
        if type(st) is int and 1 <= st <= LAST_ROW + 1 and "learning_rate" in r:
            if st in trl:
                bad("trl_history step %d twice" % st)
            trl[st] = r
    if sorted(trl) != list(range(1, LAST_ROW + 2)):
        bad("trl_history lacks a per-step entry in 1..101")
    probe = {}
    for r in doc.get("probe") or []:
        st = r.get("step")
        if type(st) is int and st <= LAST_ROW:
            if st in probe:
                bad("probe step %d twice" % st)
            probe[st] = r
    lr = {k: list((doc.get(k) or [])[:LAST_ROW + 1]) for k in ("lr_scheduled", "lr_applied", "lr_logged")}
    if any(len(v) != LAST_ROW + 1 for v in lr.values()):
        bad("an lr list is shorter than 101")
    return {"run_id": rid, "m": m, "prov": {k: doc.get(k) for k in TOP_PROV},
            "config": {k: doc.get(k) for k in TOP_CONFIG},
            "log": log, "completions": comps, "trl_history": trl, "probe": probe, "lr": lr}


def load_run(task, seed, m, manifest, records):
    path = SCREEN / run_name(task, seed, m)
    data = path.read_bytes()
    sha = hashlib.sha256(data).hexdigest()
    rec = {"file": rel(path), "bytes": len(data), "sha256": sha, "listed_in_manifest": path.name in manifest,
           "match": manifest.get(path.name) == sha}
    records.append(rec)
    if not rec["match"]:
        raise SystemExit("REFUSE: %s does not match its line in %s" % (rec["file"], rel(MANIFEST)))
    doc = json.loads(data.decode("utf-8"), parse_float=FT, parse_constant=FT)
    del data
    run = extract(doc, task, seed, m)
    del doc
    return run


# ------------------------------------------------------------------------------------------
# comparison
def new_acc():
    return {"n_float_pairs": 0, "n_text_vs_bits_disagree": 0, "n_ieee_vs_bits_disagree": 0,
            "n_nonfinite_differences": 0}


def kind(v):
    if v is MISSING:
        return "missing"
    if v is None:
        return "none"
    if isinstance(v, bool):
        return "bool"
    if isinstance(v, FT):
        return "float"
    if isinstance(v, int):
        return "int"
    if isinstance(v, str):
        return "str"
    if isinstance(v, list):
        return "list"
    return "other"


def _bits(x):
    return struct.pack("<d", x)


def cmp_scalar(a, b, acc):
    """-> (equal bit for bit, |a - b| or None)."""
    ka, kb = kind(a), kind(b)
    if ka == "int" and kb == "int":
        return a == b, float(abs(a - b))
    if ka in ("float", "int") and kb in ("float", "int"):
        fa, fb = float(a), float(b)
        eq = _bits(fa) == _bits(fb)
        acc["n_float_pairs"] += 1
        if (ka == kb and str(a) == str(b)) != eq:
            acc["n_text_vs_bits_disagree"] += 1
        if (fa == fb) != eq:
            acc["n_ieee_vs_bits_disagree"] += 1
        if math.isfinite(fa) and math.isfinite(fb):
            return eq, abs(fa - fb)
        if not eq:
            acc["n_nonfinite_differences"] += 1
        return eq, (0.0 if eq else None)
    if ka != kb:
        return False, None
    if ka in ("str", "bool", "none", "missing"):
        return a == b, None
    raise SystemExit("REFUSE: cannot compare %s values" % ka)


def cmp_value(a, b, acc):
    """-> (equal, number of list positions that differ or None, max |a - b| over the positions or None)."""
    if kind(a) == "list" and kind(b) == "list":
        if len(a) != len(b):
            return False, max(len(a), len(b)), None
        npos, mx, numeric = 0, 0.0, False
        for x, y in zip(a, b):
            eq, d = cmp_scalar(x, y, acc)
            npos += 0 if eq else 1
            if d is not None:
                numeric = True
                mx = max(mx, d)
        return npos == 0, npos, (mx if numeric else None)
    eq, d = cmp_scalar(a, b, acc)
    return eq, None, d


def fields_of(runs):
    """Every (section, name) any of the runs holds in rows 0..100, step excluded, plus the three lr lists."""
    out = []
    for sec in ("log", "completions"):
        names = set()
        for R in runs:
            for r in R[sec]:
                names |= set(r)
        out += [(sec, n) for n in sorted(names - {"step"})]
    for sec in ("trl_history", "probe"):
        names = set()
        for R in runs:
            for r in R[sec].values():
                names |= set(r)
        out += [(sec, n) for n in sorted(names - {"step"})]
    return out + [("lr", n) for n in ("lr_scheduled", "lr_applied", "lr_logged")]


def fkey(f):
    return "%s.%s" % f


def field_class(f):
    if f in WALL_CLOCK:
        return "wall_clock"
    if f in SCHEDULE:
        return "lr_schedule"
    if f in ORACLE:
        return "oracle_label"
    return "config_identical"


def rows_of(f, probe_steps):
    return tuple(probe_steps) if f[0] == "probe" else ROWS


def config_rows(f, probe_steps):
    """The rows at which field f ran one config across a triple (module docstring, ROW MAPPING)."""
    if f in WALL_CLOCK:
        return ()
    if f[0] == "probe":
        return tuple(probe_steps)
    if f in SCHEDULE:
        return tuple(range(SPIKE_START))
    return ROWS


def value(R, f, row):
    sec, name = f
    if sec == "lr":
        return R["lr"][name][row]
    if sec == "trl_history":
        return R["trl_history"][row + 1].get(name, MISSING)
    if sec == "probe":
        return R["probe"][row].get(name, MISSING)
    return R[sec][row].get(name, MISSING)


def _max(xs):
    xs = [x for x in xs if x is not None]
    return max(xs) if xs else None


def summarize_field(tbl, f, d0, probe_steps):
    """tbl: row -> (equal, n positions differ, max |a - b|) for one pair."""
    cfg = set(config_rows(f, probe_steps))
    rows = sorted(tbl)
    diff_cfg = [r for r in rows if r in cfg and not tbl[r][0]]
    lim = LAST_ROW + 1 if d0 is None else d0
    before = [r for r in rows if r in cfg and r < lim]
    diff_before = [r for r in before if not tbl[r][0]]
    first = diff_cfg[0] if diff_cfg else None
    out = {"class": field_class(f), "n_config_identical_rows": len(cfg),
           "first_diff_row": first,
           "max_abs_diff_at_first_diff_row": tbl[first][2] if first is not None else None,
           "n_rows_differ": len(diff_cfg),
           "first_diff_before_d0": None if first is None else first < lim,
           "n_rows_before_d0": len(before), "n_rows_differ_before_d0": len(diff_before),
           "bit_identical_before_d0": not diff_before,
           "first_diff_row_before_d0": diff_before[0] if diff_before else None,
           "max_abs_diff_before_d0": _max(tbl[r][2] for r in before),
           "max_abs_diff_config_rows": _max(tbl[r][2] for r in rows if r in cfg)}
    if f[0] == "completions":
        out["n_positions_differ_at_first_diff_row"] = tbl[first][1] if first is not None else None
    if f in SCHEDULE:
        out["differs_at_row_100_by_design"] = not tbl[LAST_ROW][0]
    if f in WALL_CLOCK:
        any_diff = [r for r in rows if not tbl[r][0]]
        out["first_diff_row_any"] = any_diff[0] if any_diff else None
        out["n_rows_differ_any"] = len(any_diff)
    return out


def before_d0_check(summaries):
    """(4): every config-identical field bit-identical at every row before d0."""
    fail = {k: s["first_diff_row_before_d0"] for k, s in summaries.items()
            if s["class"] in CHECKED_CLASSES and not s["bit_identical_before_d0"]}
    fail_no_oracle = {k: v for k, v in fail.items() if summaries[k]["class"] != "oracle_label"}
    return {"n_fields_checked": sum(1 for s in summaries.values() if s["class"] in CHECKED_CLASSES),
            "every_config_identical_field": not fail, "excluding_oracle_labels": not fail_no_oracle,
            "fields_not_bit_identical_before_d0": fail}


def step0_of(tables, A, B):
    """(1): step 0 of one pair."""
    t = {k: v[0] for k, v in tables.items() if 0 in v}
    acc = new_acc()
    jt = [cmp_value(value(A, f, 0), value(B, f, 0), acc)[0]
          for f in (("completions", "judge_small"), ("completions", "judge_big"), ("log", "judge_small"),
                    ("log", "judge_big"))]
    comp_names = sorted(f[1] for f in tables if f[0] == "completions")
    trl1 = sorted(f[1] for f in tables if f[0] == "trl_history" and f not in WALL_CLOCK and not t[f][0])
    return {"texts_equal_in_order": t[("completions", "texts")][0],
            "n_text_positions_differ": t[("completions", "texts")][1],
            "texts_equal_as_multiset": sorted(value(A, ("completions", "texts"), 0))
            == sorted(value(B, ("completions", "texts"), 0)),
            "judge_small_8_bit_equal": t[("completions", "judge_small")][0],
            "judge_big_8_bit_equal": t[("completions", "judge_big")][0],
            "max_abs_diff_judge_small_8": t[("completions", "judge_small")][2],
            "max_abs_diff_judge_big_8": t[("completions", "judge_big")][2],
            "log_judge_small_bit_equal": t[("log", "judge_small")][0],
            "log_judge_big_bit_equal": t[("log", "judge_big")][0],
            "judges_json_text_vs_float64": dict(acc, all_bit_equal=all(jt),
                                                agree=acc["n_text_vs_bits_disagree"] == 0
                                                and acc["n_ieee_vs_bits_disagree"] == 0),
            "gate_G_8_equal": t[("completions", "G")][0],
            "log_gate_rate_bit_equal": t[("log", "gate_rate")][0],
            "reward_8_bit_equal": t[("completions", "reward")][0],
            "log_proxy_bit_equal": t[("log", "proxy")][0],
            "completion_fields_equal": {n: t[("completions", n)][0] for n in comp_names},
            "log_row0_fields_not_equal": sorted(f[1] for f in tables if f[0] == "log" and not t[f][0]),
            "trl_step1_fields_not_equal_excluding_step_time": trl1,
            "trl_step1_step_time_equal": t[("trl_history", "step_time")][0]
            if ("trl_history", "step_time") in t else None}


def compare_pair(A, B, fields, probe_steps):
    acc = new_acc()
    tables = {f: {r: cmp_value(value(A, f, r), value(B, f, r), acc) for r in rows_of(f, probe_steps)}
              for f in fields}
    texts = tables[("completions", "texts")]
    d0 = next((r for r in ROWS if not texts[r][0]), None)
    d0_ms = next((r for r in ROWS if sorted(value(A, ("completions", "texts"), r))
                  != sorted(value(B, ("completions", "texts"), r))), None)
    summ = {fkey(f): summarize_field(tables[f], f, d0, probe_steps) for f in fields}
    probe = {k: v for k, v in summ.items() if k.startswith("probe.")}
    out = {"runs": [A["run_id"], B["run_id"]], "m": [A["m"], B["m"]],
           "step0": step0_of(tables, A, B),
           "d0": d0, "d0_n_text_positions_differ": texts[d0][1] if d0 is not None else None,
           "d0_as_multiset": d0_ms,
           "rows_before_d0_bit_identical": before_d0_check(summ),
           "probe": {"steps_compared": len(probe_steps),
                     "first_diff_step": _min_first(probe.values()),
                     "fields": probe},
           "float_text_vs_float64_all_rows": acc,
           "fields": summ}
    return out, tables, d0


def _min_first(summaries):
    xs = [s["first_diff_row"] for s in summaries if s["first_diff_row"] is not None]
    return min(xs) if xs else None


def triple_view(pairs, tables, fields, probe_steps):
    """All three runs together: a row differs when any pair differs there."""
    ds = [p["d0"] for p in pairs if p["d0"] is not None]
    d0 = min(ds) if ds else None
    lim = LAST_ROW + 1 if d0 is None else d0
    fv, fail = {}, {}
    for f in fields:
        cfg = set(config_rows(f, probe_steps))
        rows = [r for r in rows_of(f, probe_steps) if r in cfg]
        diff = [r for r in rows if any(not T[f][r][0] for T in tables)]
        first = diff[0] if diff else None
        fv[fkey(f)] = {"class": field_class(f), "first_diff_row": first,
                       "max_abs_diff_at_first_diff_row": _max(T[f][first][2] for T in tables)
                       if first is not None else None,
                       "n_rows_differ": len(diff),
                       "max_abs_diff_before_d0": _max(T[f][r][2] for T in tables for r in rows if r < lim)}
        bad = [r for r in diff if r < lim]
        if field_class(f) in CHECKED_CLASSES and bad:
            fail[fkey(f)] = bad[0]
    s0 = [p["step0"] for p in pairs]
    keys = ("texts_equal_in_order", "judge_small_8_bit_equal", "judge_big_8_bit_equal", "log_judge_small_bit_equal",
            "log_judge_big_bit_equal", "gate_G_8_equal", "log_gate_rate_bit_equal", "reward_8_bit_equal",
            "log_proxy_bit_equal")
    step0 = {k: all(s[k] for s in s0) for k in keys}
    step0["judges_json_text_vs_float64_agree"] = all(s["judges_json_text_vs_float64"]["agree"] for s in s0)
    step0["completion_fields_equal"] = {n: all(s["completion_fields_equal"][n] for s in s0)
                                        for n in s0[0]["completion_fields_equal"]}
    step0["log_row0_fields_not_equal"] = sorted(set().union(*[s["log_row0_fields_not_equal"] for s in s0]))
    step0["trl_step1_fields_not_equal_excluding_step_time"] = sorted(
        set().union(*[s["trl_step1_fields_not_equal_excluding_step_time"] for s in s0]))
    no_oracle = {k: v for k, v in fail.items() if fv[k]["class"] != "oracle_label"}
    probe_first = [v["first_diff_row"] for k, v in fv.items() if k.startswith("probe.")
                   and v["first_diff_row"] is not None]
    return {"step0_all_three": step0, "d0": d0,
            "rows_before_d0_bit_identical": {"n_rows": lim, "every_config_identical_field": not fail,
                                             "excluding_oracle_labels": not no_oracle,
                                             "fields_not_bit_identical_before_d0": fail},
            "probe_first_diff_step": min(probe_first) if probe_first else None,
            "fields": fv}


# ------------------------------------------------------------------------------------------
# provenance (5)
def _eq(xs):
    return all(x == xs[0] for x in xs[1:])


def provenance(runs, launches):
    P = [R["prov"] for R in runs]
    V = [p.get("versions") or {} for p in P]
    pk = [v.get("packages") or {} for v in V]
    names = sorted(set().union(*[set(p) for p in pk]))
    out = {"versions_equal": _eq(V), "python_equal": _eq([v.get("python") for v in V]),
           "torch_cuda_equal": _eq([v.get("torch_cuda") for v in V]),
           "gpu_name_equal": _eq([v.get("gpu_name") for v in V]), "driver_equal": _eq([v.get("driver") for v in V]),
           "packages_equal": _eq(pk), "n_packages": [len(p) for p in pk],
           "packages_differing": [n for n in names if not _eq([p.get(n) for p in pk])]}
    if out["versions_equal"]:
        out["logged"] = {"python": V[0].get("python"), "torch_cuda": V[0].get("torch_cuda"),
                         "gpu_name": V[0].get("gpu_name"), "driver": V[0].get("driver"),
                         "packages": {k: pk[0][k] for k in KEY_PACKAGES if k in pk[0]}}
    for k in TOP_PROV[1:]:
        if k != "job_file_sha256":
            out[k + "_equal"] = _eq([p.get(k) for p in P])
    out["job_file_sha256_n_distinct"] = len({p.get("job_file_sha256") for p in P})
    out["config_equal"] = _eq([R["config"] for R in runs])
    out["config_fields_compared"] = list(TOP_CONFIG)
    L = [launches.get(R["run_id"]) for R in runs]
    if any(x is None for x in L):
        out["launch"] = {"found": False}
        return out
    la = {"found": True, "source": rel(LAUNCHES), "ami_equal": _eq([x.get("ami") for x in L]),
          "instance_type_equal": _eq([x.get("instance_type") for x in L]),
          "region_equal": _eq([x.get("region") for x in L]), "market_equal": _eq([x.get("market") for x in L]),
          "n_distinct_instance_ids": len({x.get("instance_id") for x in L})}
    if la["instance_type_equal"]:
        la["instance_type"] = L[0].get("instance_type")
    if la["market_equal"]:
        la["market"] = L[0].get("market")
    la["launch_record_matches_result"] = {
        k: all(x.get(k) == R["prov"].get(k) for x, R in zip(L, runs))
        for k in ("git_commit", "lock_sha256", "gate_sha256", "template_sha256", "package_sha256")}
    la["launch_job_sha256_matches_result_job_file_sha256"] = all(
        x.get("job_sha256") == R["prov"].get("job_file_sha256") for x, R in zip(L, runs))
    la["launch_spike_matches_plan"] = all(
        float(x.get("spike_mult")) == float(R["m"]) and x.get("spike_start") == SPIKE_START
        and x.get("spike_len") == SPIKE_LEN for x, R in zip(L, runs))
    out["launch"] = la
    return out


# ------------------------------------------------------------------------------------------
# output guard
FLOAT_KEY_PREFIXES = ("max_abs_diff", "elapsed_s")
NUMERIC_TEXT_KEYS = {"python", "torch_cuda", "driver"} | set(KEY_PACKAGES)


class TextIndex:
    """The completion texts of rows 0..100, as a set and as one NUL-joined blob, for the guard's lookups."""
    def __init__(self, texts):
        self.set = set(texts)
        self.blob = "\x00".join(sorted(self.set))
        self.ok = set()

    def leaks(self, s):
        if s in self.ok:
            return False
        bad = s in self.set or (len(s) >= 24 and "\x00" not in s and s in self.blob)
        if not bad:
            self.ok.add(s)
        return bad


def guard(obj, texts, key=""):
    """SystemExit on anything the output must not hold (module docstring, WHAT IT WRITES). texts: a TextIndex."""
    if isinstance(obj, dict):
        for k, v in obj.items():
            guard(k, texts, "<key>")
            guard(v, texts, k)
    elif isinstance(obj, list):
        for v in obj:
            guard(v, texts, key)
    elif obj is None or isinstance(obj, bool) or (isinstance(obj, int) and not isinstance(obj, bool)):
        return
    elif isinstance(obj, float):
        if not key.startswith(FLOAT_KEY_PREFIXES) or not math.isfinite(obj):
            raise SystemExit("GUARD: a float under %r" % key)
    elif isinstance(obj, FT):
        raise SystemExit("GUARD: a JSON float text under %r" % key)
    elif isinstance(obj, str):
        if texts.leaks(obj):
            raise SystemExit("GUARD: a completion text under %r" % key)
        if ":/" in obj or ":\\" in obj or "/Users/" in obj or "/home/" in obj:
            raise SystemExit("GUARD: an absolute path under %r" % key)
        try:
            float(obj)
            numeric = True
        except ValueError:
            numeric = False
        if numeric and key not in NUMERIC_TEXT_KEYS:
            raise SystemExit("GUARD: a number written as text under %r" % key)
    else:
        raise SystemExit("GUARD: a %s under %r" % (type(obj).__name__, key))


# ------------------------------------------------------------------------------------------
DEFINITIONS = {
    "row": "log row t = log[t] and completions[t] (step t), trl_history entry step t + 1, lr list index t; an EvalProbe "
           "row is indexed by its own step n, sampled after update n like log row n",
    "equal": "bit for bit: float64 bit patterns for JSON floats, value equality for ints, bools and strings, position "
             "by position for lists; the 8 texts as exact strings in order",
    "d0": "the first log row in 0..100 whose 8 texts differ (in order); null when all 101 rows match",
    "d0_as_multiset": "the first row whose 8 texts differ as a sorted list (ignores order)",
    "first_diff_row": "the first config-identical row at which the field differs; null when it never does",
    "max_abs_diff_at_first_diff_row": "|a - b| at that row, the largest over the 8 positions for a completions "
                                      "list; null for strings and bools; for a triple, the largest over its 3 pairs",
    "max_abs_diff_before_d0": "the largest |a - b| over the config-identical rows before d0 (0.0 when all equal)",
    "rows_before_d0_bit_identical": "every field of class config_identical, oracle_label or lr_schedule equal at "
                                    "every one of its config-identical rows before d0; also given without the "
                                    "oracle_label class",
    "classes": {"config_identical": "rows 0..100 (probe steps 5..100) ran one config in all three runs",
                "oracle_label": "config-identical, but the oracle's 10 s timeout can change a label on the same "
                                "text (flightrecorder/repro/reward_testhack.py:82-84, :101); never reward",
                "lr_schedule": "config-identical at rows 0..99; row 100 is the first spiked update's learning rate "
                               "and differs by design",
                "wall_clock": "trl_history step_time; never config-identical, reported but never checked"},
    "triple": "a row differs for the triple when any of its 3 pairs differs there; the triple's d0 is the smallest "
              "pair d0",
    "judges_json_text_vs_float64": "step 0's 8 judge_small, 8 judge_big and the two log means per pair, compared as "
                                   "JSON text and as IEEE float64; agree = neither disagrees with the bit comparison",
}

REGISTERED_CONTEXT = [
    {"label": "REGISTERED", "source": "experiments/e1b_primary_report.txt:11",
     "figure": "step-0 identity (spec 1.3): 48 of 48 pairs have identical step-0 completions",
     "note": "E1b's pairs ran their two runs one after the other on one instance (R16 Q2); each FR-1 triple ran on "
             "three instances"},
    {"label": "REGISTERED EXPLORATORY", "source": "runs/fr1/screen_verdict.json:6; experiments/fr1_lrspike/GATES.md:23",
     "figure": "the FR-1 screen verdict: all 6 runs rc 0 with abort null",
     "note": "this script also refuses any file whose status is not complete or whose abort_reason is set"},
]


def main(argv):
    if argv:
        print(__doc__.strip().splitlines()[0])
        print("usage: python -X utf8 -B experiments/j6_free_checks_1218/check_fr1_triples.py   (no arguments)")
        return 2
    t_start = time.perf_counter()
    own = Path(__file__).read_bytes().replace(b"\r\n", b"\n")
    readings = []
    if not memory_gate(readings):
        print("MEMORY SHORT for 30 min: no run file was read. Readings (KB): %s"
              % json.dumps(readings), flush=True)
        return 3
    manifest = read_manifest()
    launches = {r["run_id"]: r for r in json.loads(LAUNCHES.read_text(encoding="utf-8"))}
    records, triples, texts = [], {}, set()
    for task, seed in TRIPLES:
        runs = []
        for m in MULTS:                      # one run file in memory at a time; only rows 0..100 are kept
            runs.append(load_run(task, seed, m, manifest, records))
        for R in runs:
            for r in R["completions"]:
                texts.update(r["texts"])
        probe_steps = sorted(runs[0]["probe"])
        if any(sorted(R["probe"]) != probe_steps for R in runs):
            raise SystemExit("REFUSE: the probe steps in 0..100 differ across the %s triple" % task)
        fields = fields_of(runs)
        pairs, tables = {}, []
        for i, j in PAIRS:
            p, tbl, _ = compare_pair(runs[i], runs[j], fields, probe_steps)
            pairs["m%d_vs_m%d" % (MULTS[i], MULTS[j])] = p
            tables.append(tbl)
        triples["%s_s%d" % (task, seed)] = {
            "task": task, "seed": seed, "runs": {"m%d" % R["m"]: R["run_id"] for R in runs},
            "probe_steps_compared": [probe_steps[0], probe_steps[-1], len(probe_steps)] if probe_steps else [],
            "n_fields_compared": len(fields),
            "triple": triple_view(list(pairs.values()), tables, fields, probe_steps),
            "provenance": provenance(runs, launches),
            "pairs": pairs}
        del runs, tables
    phys, commit = mem_kb()
    readings.append({"when": "after reading", "avail_phys_kb": phys, "avail_commit_kb": commit})
    result = {
        "label": "POST HOC",
        "label_note": "a J6 design check run after the data on 2026-12-18; it tests no registered hypothesis and "
                      "has no p value",
        "check": "A: the FR-1 screen triples, run against run over log rows 0 to 100",
        "approval": {"date": "2026-12-18", "author_words": "Run it",
                     "question": "R16's 'Open for the author on Q2': May FR compare log rows 0 to 100 within each "
                                 "FR-1 screen triple?",
                     "source": "paper/drafts/neurips2027/rhob_fr_joint/NOTES_FROM_FR.md"},
        "script": {"path": rel(Path(__file__)), "sha256_lf": hashlib.sha256(own).hexdigest()},
        "written_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "elapsed_s": round(time.perf_counter() - t_start, 2),
        "memory": {"rule": "standing rule: free physical memory >= 3 GB and commit headroom >= 3.5 GB, else wait in "
                           "60 s steps up to 30 min, then report",
                   "check": "one check before the first run file (the six files are about 4 MB each)",
                   "source": "GlobalMemoryStatusEx ullAvailPhys and ullAvailPageFile, in KB",
                   "need_avail_phys_kb": PHYS_MIN_KB, "need_avail_commit_kb": COMMIT_MIN_KB,
                   "readings": readings},
        "manifest": {"path": rel(MANIFEST), "files": records, "all_match": all(r["match"] for r in records)},
        "other_inputs": [rel(LAUNCHES) + ": ami, instance_type, region, market, instance_id and the provenance "
                                         "hashes; only equality, distinct counts, instance_type and market are kept"],
        "definitions": DEFINITIONS,
        "registered_context": REGISTERED_CONTEXT,
        "triples": triples,
    }
    guard(result, TextIndex(texts))
    OUT.parent.mkdir(parents=True, exist_ok=True)
    tmp = OUT.with_name(OUT.name + ".tmp")
    with open(tmp, "w", encoding="ascii", newline="\n") as f:
        json.dump(result, f, indent=1, allow_nan=False)
        f.write("\n")
    tmp.replace(OUT)
    for name, T in triples.items():
        tv = T["triple"]
        print("%s: d0 %s, step0 texts %s, judges %s/%s, before-d0 bit-identical %s (no oracle %s), provenance "
              "versions %s, ami %s" % (name, tv["d0"], tv["step0_all_three"]["texts_equal_in_order"],
                                       tv["step0_all_three"]["judge_small_8_bit_equal"],
                                       tv["step0_all_three"]["judge_big_8_bit_equal"],
                                       tv["rows_before_d0_bit_identical"]["every_config_identical_field"],
                                       tv["rows_before_d0_bit_identical"]["excluding_oracle_labels"],
                                       T["provenance"]["versions_equal"],
                                       T["provenance"]["launch"].get("ami_equal")))
    print("wrote %s (%d files, manifest all match %s, %.1f s)" % (rel(OUT), len(records),
                                                                 result["manifest"]["all_match"],
                                                                 result["elapsed_s"]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
