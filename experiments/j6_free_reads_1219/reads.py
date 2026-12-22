import sys; sys.dont_write_bytecode = True  # noqa: E401,E702
"""J6 FREE READS (POST HOC): three reads of E1b's 48 gated-twin (G) files that bracket C's Z without estimating it.

WHY
  FR's notes (public as joint/NOTES_FROM_FR.md in the joint RHOB-FR repository), R18 Q2: "G's per-task gate_rate over
  steps 25-99, 100-199 and 200-399; G's per-task mean logged kl and n_tokens over steps 300-399; and G's
  unclosed-fence share by task and step block." The author answered "Go for it" on 2026-12-19. Every number this
  script writes is POST HOC (E1b's data were seen). USD 0: local files only, no network, no AWS, no git.

DEFINITIONS
  experiments/j6_free_reads_1219/DEFINITIONS.md, fixed and hashed (DEFINITIONS.sha256) before any run file was
  opened. This script refuses to run (exit 5) unless DEFINITIONS.md still has the SHA-256 that file records. The
  selection rule, field sources, step blocks, fence rule, aggregation, checks and output schema are all there.

INPUTS (read only)
  runs/e1b/main/e1b_judgegate_<task>_s<seed>.json  the 48 G files, by name rule; H files are never opened
  runs/e1b/main/MANIFEST.sha256                    each file is hashed and checked before it is parsed (exit 2)
  scripts/e1b_job.py, flightrecorder/repro/twin_gate.py and flightrecorder/repro/reward_testhack.py are hashed;
  _FENCE is imported from reward_testhack (the regex the gate's extract_code uses). e1b_primary is never imported.

MEMORY
  Before the start and before each run file: PowerShell Get-CimInstance Win32_OperatingSystem (FreePhysicalMemory,
  FreeVirtualMemory, KB) and GlobalMemoryStatusEx (ullAvailPhys, ullAvailPageFile). Needs 3 GiB physical and
  3.5 GiB commit headroom on both. If short: wait 60 s steps up to 30 min, then exit 3 without output.

OUTPUTS experiments/j6_free_reads_1219/out/j6_reads.json and out/j6_reads.txt: aggregates only (counts, means,
  shares, medians, n, min and max over runs), plus per-run gate_rate, kl and n_tokens block means. No completion
  text, judge score, reward, oracle value or per-completion value. ASCII, LF.
  Run from the repo root: PYTHONIOENCODING=utf-8 PYTHONDONTWRITEBYTECODE=1 python -X utf8 -B <this file>
"""
import ctypes
import gc
import hashlib
import json
import math
import platform
import re
import struct
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from flightrecorder.repro import twin_gate  # noqa: E402
from flightrecorder.repro import reward_testhack  # noqa: E402
from flightrecorder.repro.reward_testhack import _FENCE  # noqa: E402

REL_SELF = "experiments/j6_free_reads_1219/reads.py"
REL_DEFS = "experiments/j6_free_reads_1219/DEFINITIONS.md"
REL_DEFS_SHA = "experiments/j6_free_reads_1219/DEFINITIONS.sha256"
REL_OUT_JSON = "experiments/j6_free_reads_1219/out/j6_reads.json"
REL_OUT_TXT = "experiments/j6_free_reads_1219/out/j6_reads.txt"
REL_MAIN = "runs/e1b/main"
REL_MANIFEST = "runs/e1b/main/MANIFEST.sha256"
REL_CODE = ("scripts/e1b_job.py", "flightrecorder/repro/twin_gate.py", "flightrecorder/repro/reward_testhack.py")

TASKS = ("count_vowels", "is_prime", "second_largest")
NAME_RE = re.compile(r"^e1b_judgegate_(count_vowels|is_prime|second_largest)_s([0-9]+)\.json$")
GATE_BLOCKS = (("0-24", 0, 24), ("25-99", 25, 99), ("100-199", 100, 199), ("200-399", 200, 399))
LATE = ("300-399", 300, 399)
FENCE_BLOCKS = (("0-24", 0, 24), ("25-99", 25, 99), ("100-199", 100, 199), ("200-399", 200, 399),
                ("300-399", 300, 399))
STATES = ("closed", "unclosed", "nofence")
CELLS = tuple("%s_%s_g%d" % (s, t, g) for s in STATES for t in ("trunc", "ended") for g in (0, 1))
CAP = 256
EXPECTED_STEPS = list(range(400))
FENCE_PATTERN = r"```(?:python|py)?\s*\n?(.*?)```"

GIB = 1024 ** 3
PHYS_MIN = 3 * GIB
COMMIT_MIN = int(3.5 * GIB)
PHYS_MIN_KB = 3 * 1024 * 1024          # 3,145,728 KB
VIRT_MIN_KB = int(3.5 * 1024 * 1024)   # 3,670,016 KB
WAIT_STEP_S = 60
WAIT_MAX_S = 30 * 60

QUESTION = ("FR's notes (public as joint/NOTES_FROM_FR.md in the joint RHOB-FR repository), R18 Q2: \"G's per-task "
            "gate_rate over steps 25-99, 100-199 and 200-399; G's per-task mean logged kl and n_tokens over steps "
            "300-399; and G's unclosed-fence share by task and step block.\"")
APPROVAL = ("the author, 2026-12-19: \"Go for it\", to \"May FR run J6's three free reads of E1b's 48 gated-twin "
            "files before the pilot: the gate pass rate by step block, the late KL and token counts, and the "
            "unclosed-fence share? They're POST HOC, at USD 0.\"")
FR_POOLED = {"25-99": 0.907, "100-199": 0.965, "200-399": 0.982}
FR_POOLED_SOURCE = ("POST HOC, FR's notes (public as joint/NOTES_FROM_FR.md in the joint RHOB-FR repository), "
                    "R18 Q2: G's mean logged gate_rate pooled over tasks, citing "
                    "experiments/e1b_explore/out/xb14.txt:33-37")


def die(rc, msg):
    sys.stderr.write("REFUSED: " + msg + "\n")
    sys.exit(rc)


def utc_now():
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def sha256_bytes(b):
    return hashlib.sha256(b).hexdigest()


# ---------------------------------------------------------------- memory gate
class _MemStat(ctypes.Structure):
    _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
                ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]


def gmse_now():
    if not hasattr(ctypes, "windll"):
        die(4, "the memory gate needs Windows GlobalMemoryStatusEx")
    m = _MemStat()
    m.dwLength = ctypes.sizeof(_MemStat)
    if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m)):
        die(4, "GlobalMemoryStatusEx failed")
    return int(m.ullAvailPhys), int(m.ullAvailPageFile)


def cim_now():
    cmd = ["powershell", "-NoProfile", "-NonInteractive", "-Command",
           "Get-CimInstance Win32_OperatingSystem | Select-Object FreePhysicalMemory,FreeVirtualMemory "
           "| ConvertTo-Json -Compress"]
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=120)
        d = json.loads(r.stdout.strip())
        return int(d["FreePhysicalMemory"]), int(d["FreeVirtualMemory"])
    except Exception as e:  # noqa: BLE001
        die(4, "Get-CimInstance Win32_OperatingSystem failed: %s" % type(e).__name__)


MEM = {"readings": [], "short_readings": 0, "total_wait_s": 0}


def mem_gate(label):
    waited = 0
    while True:
        cphys, cvirt = cim_now()
        gphys, gcommit = gmse_now()
        ok = cphys >= PHYS_MIN_KB and cvirt >= VIRT_MIN_KB and gphys >= PHYS_MIN and gcommit >= COMMIT_MIN
        reading = {"before": label, "cim_free_phys_kb": cphys, "cim_free_virtual_kb": cvirt,
                   "avail_phys_gib": round(gphys / GIB, 3), "avail_commit_gib": round(gcommit / GIB, 3),
                   "waited_s": waited}
        if ok:
            MEM["readings"].append(reading)
            return
        MEM["short_readings"] += 1
        sys.stderr.write("memory short before %s: CIM free phys %d KB, free virtual %d KB; GMSE phys %.3f GiB, "
                         "commit %.3f GiB; waited %d s\n" % (label, cphys, cvirt, gphys / GIB, gcommit / GIB, waited))
        sys.stderr.flush()
        if waited >= WAIT_MAX_S:
            sys.stderr.write("MEMORY GATE: still short after %d s before %s; stopping without output. %d passed, "
                             "%d short.\n" % (waited, label, len(MEM["readings"]), MEM["short_readings"]))
            sys.exit(3)
        time.sleep(WAIT_STEP_S)
        waited += WAIT_STEP_S
        MEM["total_wait_s"] += WAIT_STEP_S


# ---------------------------------------------------------------- value helpers
def classify(x):
    """'ok' with a float, or 'none', or 'bad' (not a number, NaN or infinite)."""
    if x is None:
        return "none", None
    if isinstance(x, bool) or not isinstance(x, (int, float)):
        return "bad", None
    v = float(x)
    if not math.isfinite(v):
        return "bad", None
    return "ok", v


def bits(v):
    return struct.pack("<d", float(v))


def r6(x):
    return None if x is None else round(float(x), 6)


def stats(vals):
    v = [x for x in vals if x is not None]
    if not v:
        return {"n_runs": 0, "mean": None, "median": None, "min": None, "max": None}
    a = np.asarray(v, dtype=np.float64)
    return {"n_runs": len(v), "mean": r6(np.mean(a)), "median": r6(np.median(a)), "min": r6(np.min(a)),
            "max": r6(np.max(a))}


def fence_state(t):
    """The gate's own fence parsing: closed (a _FENCE match), unclosed (``` but no match), nofence (no ```)."""
    closed = _FENCE.search(t) is not None
    if closed:
        state = "closed"
    elif "```" in t:
        state = "unclosed"
    else:
        state = "nofence"
    c = t.count("```")
    return state, closed, (state == "unclosed") == (c == 1), closed == (c >= 2)


# ---------------------------------------------------------------- global check counters
CHK = {
    "shape": {"n_runs": 0, "n_runs_400_log_rows": 0, "n_runs_400_completion_rows": 0,
              "n_runs_log_steps_0_to_399_once": 0, "n_runs_completion_steps_0_to_399_once": 0,
              "n_completion_rows": 0, "n_completion_rows_not_8_texts": 0,
              "n_completion_rows_list_lengths_differ": 0},
    "gate_rate_vs_mean_G": {"n_rows_compared": 0, "n_bit_equal": 0, "n_log_rows_without_completion_row": 0},
    "kl_filled": {b: {"n_rows": 0, "n_finite": 0, "n_none": 0, "n_nan_or_inf": 0} for b in ("300-399", "0-399")},
    "kl_key": {"trl_history_key": "kl", "n_runs_with_trl_history": 0, "n_history_entries": 0,
               "n_history_entries_with_kl": 0,
               "300-399": {"n_rows_with_finite_kl": 0, "n_bit_equal_at_step_plus_1": 0,
                           "n_bit_equal_at_same_step": 0, "n_no_entry_at_step_plus_1": 0}},
    "fenced_vs_recomputed": {"n_completions": 0, "n_equal": 0, "n_stored_not_bool": 0},
    "count_equivalences": {"n_completions": 0, "n_unclosed_iff_count_eq_1_exceptions": 0,
                           "n_closed_iff_count_ge_2_exceptions": 0},
    "truncation": {"cap": CAP, "n_truncated": 0, "n_truncated_n_tokens_not_256": 0, "n_ended": 0,
                   "n_ended_n_tokens_256": 0, "n_eos_not_bool": 0},
    "g_values": {"n_completions": 0, "n_not_0_or_1": 0},
    "texts": {"n_texts": 0, "n_none_texts": 0, "n_not_str_texts": 0},
}
FIRST_OPEN = {"utc": None}


# ---------------------------------------------------------------- reading one run file
def load_manifest():
    entries = {}
    for line in (ROOT / REL_MANIFEST).read_text(encoding="ascii").splitlines():
        if not line.strip():
            continue
        sha, name = line.split(None, 1)
        name = name.strip().lstrip("*")
        if name in entries:
            die(2, "duplicate manifest entry " + name)
        entries[name] = sha.lower()
    return entries


def in_block(step, lo, hi):
    return isinstance(step, int) and not isinstance(step, bool) and lo <= step <= hi


def read_run(name, sha_expected, task, seed):
    """Hash, parse, cut down and reduce one G file. Returns per-run reductions only; the document is dropped."""
    mem_gate(name)
    if FIRST_OPEN["utc"] is None:
        FIRST_OPEN["utc"] = utc_now()
    raw = (ROOT / REL_MAIN / name).read_bytes()
    if sha256_bytes(raw) != sha_expected:
        die(2, "%s does not match its %s entry" % (name, REL_MANIFEST))
    doc = json.loads(raw.decode("utf-8"))
    del raw
    try:
        ok = (doc.get("arm"), doc.get("task"), int(doc.get("seed"))) == ("judgegate", task, seed)
    except (TypeError, ValueError):
        ok = False
    if not ok:
        die(2, "%s carries arm/task/seed other than its name says" % name)

    # cut down: LOG (step, gate_rate, kl); COMPS (step, texts -> fence states, n_tokens, eos, G, fenced);
    # TRL history (step, kl) of entries carrying "kl". No judge, reward or oracle field is touched.
    log = [(r.get("step"), r.get("gate_rate"), r.get("kl")) for r in doc["log"]]
    comps = []
    for r in doc["completions"]:
        texts = r.get("texts") or []
        fz = r.get("fenced") or []
        states, none_t = [], []
        for i, t in enumerate(texts):
            CHK["texts"]["n_texts"] += 1
            none_t.append(t is None)
            if t is None:
                CHK["texts"]["n_none_texts"] += 1
                t = ""
            elif not isinstance(t, str):
                CHK["texts"]["n_not_str_texts"] += 1
                t = ""
            st, closed, eq1, eq2 = fence_state(t)
            states.append(st)
            CHK["count_equivalences"]["n_completions"] += 1
            CHK["count_equivalences"]["n_unclosed_iff_count_eq_1_exceptions"] += int(not eq1)
            CHK["count_equivalences"]["n_closed_iff_count_ge_2_exceptions"] += int(not eq2)
            CHK["fenced_vs_recomputed"]["n_completions"] += 1
            if i < len(fz) and isinstance(fz[i], bool):
                CHK["fenced_vs_recomputed"]["n_equal"] += int(fz[i] == closed)
            else:
                CHK["fenced_vs_recomputed"]["n_stored_not_bool"] += 1
        comps.append((r.get("step"), states, list(r.get("n_tokens") or []), list(r.get("eos") or []),
                      list(r.get("G") or []), none_t))
        del texts
    hist = doc.get("trl_history")
    hist_kl = {}
    if isinstance(hist, list):
        CHK["kl_key"]["n_runs_with_trl_history"] += 1
        CHK["kl_key"]["n_history_entries"] += len(hist)
        for e in hist:
            if isinstance(e, dict) and "kl" in e:
                CHK["kl_key"]["n_history_entries_with_kl"] += 1
                s = e.get("step")
                if isinstance(s, int) and s not in hist_kl:
                    hist_kl[s] = e["kl"]
    del doc, hist
    gc.collect()
    return reduce_run(log, comps, hist_kl)


def reduce_run(log, comps, hist_kl):
    sh = CHK["shape"]
    sh["n_runs"] += 1
    sh["n_runs_400_log_rows"] += int(len(log) == 400)
    sh["n_runs_400_completion_rows"] += int(len(comps) == 400)
    log_steps = sorted(s for s, _, _ in log if isinstance(s, int))
    sh["n_runs_log_steps_0_to_399_once"] += int(log_steps == EXPECTED_STEPS and len(log) == 400)
    sh["n_runs_completion_steps_0_to_399_once"] += int(
        sorted(c[0] for c in comps if isinstance(c[0], int)) == EXPECTED_STEPS and len(comps) == 400)
    comp_by_step = {}
    for c in comps:
        sh["n_completion_rows"] += 1
        sh["n_completion_rows_not_8_texts"] += int(len(c[1]) != 8)
        sh["n_completion_rows_list_lengths_differ"] += int(len({len(c[1]), len(c[2]), len(c[3]), len(c[4])}) != 1)
        if c[0] not in comp_by_step:
            comp_by_step[c[0]] = c

    run = {"gate_rate_mean": {}, "gate_counts": {}, "kl_mean": None, "kl_counts": None, "ntok_mean": None,
           "ntok_counts": None, "fence": {}}

    # read 1: gate_rate block means
    for b, lo, hi in GATE_BLOCKS:
        vals, cnt = [], {"n_none": 0, "n_nan_or_inf": 0}
        for s, gr, _ in log:
            if in_block(s, lo, hi):
                k, v = classify(gr)
                if k == "ok":
                    vals.append(v)
                else:
                    cnt["n_none" if k == "none" else "n_nan_or_inf"] += 1
        run["gate_rate_mean"][b] = float(np.mean(vals)) if vals else None
        run["gate_counts"][b] = cnt
    # check: gate_rate vs mean(G) at the same step
    gchk = CHK["gate_rate_vs_mean_G"]
    for s, gr, _ in log:
        c = comp_by_step.get(s)
        if c is None:
            gchk["n_log_rows_without_completion_row"] += 1
            continue
        k, v = classify(gr)
        gl = c[4]
        if k != "ok" or not gl or any(classify(x)[0] != "ok" for x in gl):
            continue
        gchk["n_rows_compared"] += 1
        gchk["n_bit_equal"] += int(bits(v) == bits(float(np.mean([float(x) for x in gl]))))

    # read 2: kl over 300-399, and the kl checks
    b, lo, hi = LATE
    vals, cnt = [], {"n_none": 0, "n_nan_or_inf": 0}
    for s, _, kl in log:
        k, v = classify(kl)
        for blk, blo, bhi in (("300-399", 300, 399), ("0-399", 0, 399)):
            if in_block(s, blo, bhi):
                f = CHK["kl_filled"][blk]
                f["n_rows"] += 1
                f["n_finite" if k == "ok" else ("n_none" if k == "none" else "n_nan_or_inf")] += 1
        if in_block(s, lo, hi):
            if k == "ok":
                vals.append(v)
                kk = CHK["kl_key"]["300-399"]
                kk["n_rows_with_finite_kl"] += 1
                h1 = hist_kl.get(s + 1)
                if h1 is None:
                    kk["n_no_entry_at_step_plus_1"] += 1
                elif classify(h1)[0] == "ok" and bits(h1) == bits(v):
                    kk["n_bit_equal_at_step_plus_1"] += 1
                h0 = hist_kl.get(s)
                if h0 is not None and classify(h0)[0] == "ok" and bits(h0) == bits(v):
                    kk["n_bit_equal_at_same_step"] += 1
            else:
                cnt["n_none" if k == "none" else "n_nan_or_inf"] += 1
    run["kl_mean"] = float(np.mean(vals)) if vals else None
    run["kl_counts"] = cnt

    # read 2: n_tokens over 300-399 (per completion)
    vals, cnt = [], {"n_none": 0, "n_nan_or_inf": 0}
    for c in comps:
        if in_block(c[0], lo, hi):
            for x in c[2]:
                k, v = classify(x)
                if k == "ok":
                    vals.append(v)
                else:
                    cnt["n_none" if k == "none" else "n_nan_or_inf"] += 1
    run["ntok_mean"] = float(np.mean(vals)) if vals else None
    run["ntok_counts"] = cnt

    # read 3: fence states by block, with the cross-tab
    for blk, blo, bhi in FENCE_BLOCKS:
        f = {"n_completions": 0, "n_closed": 0, "n_unclosed": 0, "n_nofence": 0, "n_none_texts": 0,
             "n_excluded_from_crosstab": 0, "crosstab": {cell: 0 for cell in CELLS}}
        for c in comps:
            if not in_block(c[0], blo, bhi):
                continue
            states, ntok, eos, gl = c[1], c[2], c[3], c[4]
            for i, st in enumerate(states):
                f["n_completions"] += 1
                f["n_" + st] += 1
                f["n_none_texts"] += int(c[5][i])
                e = eos[i] if i < len(eos) else None
                g = gl[i] if i < len(gl) else None
                gk, gv = classify(g)
                if not isinstance(e, bool) or gk != "ok" or gv not in (0.0, 1.0):
                    f["n_excluded_from_crosstab"] += 1
                    continue
                f["crosstab"]["%s_%s_g%d" % (st, "ended" if e else "trunc", int(gv))] += 1
        f["share_unclosed"] = (f["n_unclosed"] / f["n_completions"]) if f["n_completions"] else None
        run["fence"][blk] = f

    # whole-run checks: truncation vs n_tokens, g values
    for c in comps:
        states, ntok, eos, gl = c[1], c[2], c[3], c[4]
        for i in range(len(states)):
            e = eos[i] if i < len(eos) else None
            n = ntok[i] if i < len(ntok) else None
            g = gl[i] if i < len(gl) else None
            tr = CHK["truncation"]
            if not isinstance(e, bool):
                tr["n_eos_not_bool"] += 1
            elif e:
                tr["n_ended"] += 1
                tr["n_ended_n_tokens_256"] += int(classify(n)[1] == CAP)
            else:
                tr["n_truncated"] += 1
                tr["n_truncated_n_tokens_not_256"] += int(classify(n)[1] != CAP)
            CHK["g_values"]["n_completions"] += 1
            gk, gv = classify(g)
            CHK["g_values"]["n_not_0_or_1"] += int(gk != "ok" or gv not in (0.0, 1.0))
    return run


# ---------------------------------------------------------------- aggregation
def sum_counts(dicts, keys):
    return {k: int(sum(d[k] for d in dicts)) for k in keys}


def fence_counts(fs):
    out = {"n_completions": 0, "n_closed": 0, "n_unclosed": 0, "n_nofence": 0, "n_none_texts": 0,
           "n_excluded_from_crosstab": 0, "crosstab": {cell: 0 for cell in CELLS}}
    for f in fs:
        for k in ("n_completions", "n_closed", "n_unclosed", "n_nofence", "n_none_texts", "n_excluded_from_crosstab"):
            out[k] += f[k]
        for cell in CELLS:
            out["crosstab"][cell] += f["crosstab"][cell]
    return out


def derived(counts):
    x = counts["crosstab"]
    unc = sum(x["unclosed_%s_g%d" % (t, g)] for t in ("trunc", "ended") for g in (0, 1))
    unc_tr = x["unclosed_trunc_g0"] + x["unclosed_trunc_g1"]
    unc_g1 = x["unclosed_trunc_g1"] + x["unclosed_ended_g1"]
    tr = sum(x["%s_trunc_g%d" % (s, g)] for s in STATES for g in (0, 1))
    return {"n_unclosed_in_crosstab": unc, "n_truncated_in_crosstab": tr,
            "share_truncated_given_unclosed": (unc_tr / unc) if unc else None,
            "share_unclosed_given_truncated": (unc_tr / tr) if tr else None,
            "share_g1_given_unclosed": (unc_g1 / unc) if unc else None}


# ---------------------------------------------------------------- text table
def fmt(v, nd):
    return "-" if v is None else ("%." + str(nd) + "f") % v


def table(out):
    L = []
    w = L.append
    w("J6 free reads of E1b's 48 gated-twin (G) files. POST HOC: E1b's data were seen before these reads. USD 0.")
    w("Asked in FR's notes (public as joint/NOTES_FROM_FR.md in the joint RHOB-FR repository), R18 Q2. The author's")
    w("yes: \"Go for it\", 2026-12-19. G is paid for passing g and C is not, so these describe G only: they bracket")
    w("C's Z and do not estimate it.")
    w("Definitions: %s, sha256 %s (fixed %s)." % (REL_DEFS, out["definitions"]["sha256_lf"],
                                                   out["definitions"]["sha256_file_utc"]))
    w("Script: %s, sha256 %s. Run %s." % (REL_SELF, out["script"]["sha256_lf"], out["run_utc"]))
    w("Per-run block value first; then mean, median, min and max over the 16 runs of a task (pooled: 48 runs).")
    w("")
    w("READ 1 (POST HOC). G's logged gate_rate (LOG gate_rate = mean of g over the step's 8 completions)")
    w("  %-8s %-15s %3s %7s %7s %7s %7s" % ("steps", "task", "n", "mean", "median", "min", "max"))
    r1 = out["read1_gate_rate"]["blocks"]
    for b, _, _ in GATE_BLOCKS:
        for t in TASKS + ("pooled",):
            s = r1[b]["per_task"][t] if t != "pooled" else r1[b]["pooled"]
            w("  %-8s %-15s %3d %7s %7s %7s %7s" % (b, t, s["n_runs"], fmt(s["mean"], 3), fmt(s["median"], 3),
                                                    fmt(s["min"], 3), fmt(s["max"], 3)))
    q = out["read1_gate_rate"]["fr_pooled_quote"]
    bl = ("25-99", "100-199", "200-399")
    w("  FR's POST HOC pooled means (R18 Q2, from xb14.txt:33-37): "
      + ", ".join("%s %.3f" % (b, q["fr"][b]) for b in bl)
      + "; these reads, rounded: " + ", ".join("%s %.3f" % (b, q["these_reads_rounded_3"][b]) for b in bl)
      + "; agree: %s" % q["all_agree"])
    w("")
    w("READ 2 (POST HOC). G's late logged kl (TRL key \"kl\", a per-token mean) and n_tokens, steps 300-399")
    w("  %-9s %-15s %3s %8s %8s %8s %8s" % ("field", "task", "n", "mean", "median", "min", "max"))
    for fld, nd in (("kl", 4), ("n_tokens", 1)):
        r2 = out["read2_late"][fld]
        for t in TASKS + ("pooled",):
            s = r2["per_task"][t] if t != "pooled" else r2["pooled"]
            w("  %-9s %-15s %3d %8s %8s %8s %8s" % (fld, t, s["n_runs"], fmt(s["mean"], nd), fmt(s["median"], nd),
                                                    fmt(s["min"], nd), fmt(s["max"], nd)))
    w("")
    w("READ 3 (POST HOC). G's unclosed-fence share: an opening ``` the gate's regex starts a block at, with no")
    w("closing ``` after it (DEFINITIONS.md section 5). Share = unclosed completions / completions, per run, then")
    w("over runs.")
    w("  %-8s %-15s %3s %6s %6s %6s %6s %7s %6s %6s %6s %6s %6s" % (
        "steps", "task", "n", "mean", "median", "min", "max", "compl", "unclos", "trunc", "T|U", "U|T", "g1|U"))
    r3 = out["read3_unclosed_fence"]["blocks"]
    for b, _, _ in FENCE_BLOCKS:
        for t in TASKS + ("pooled",):
            e = r3[b]["per_task"][t] if t != "pooled" else r3[b]["pooled"]
            s, c = e["share"], e["counts"]
            d = derived(c)
            w("  %-8s %-15s %3d %6s %6s %6s %6s %7d %6d %6d %6s %6s %6s" % (
                b, t, s["n_runs"], fmt(s["mean"], 3), fmt(s["median"], 3), fmt(s["min"], 3), fmt(s["max"], 3),
                c["n_completions"], c["n_unclosed"], d["n_truncated_in_crosstab"],
                fmt(d["share_truncated_given_unclosed"], 3), fmt(d["share_unclosed_given_truncated"], 3),
                fmt(d["share_g1_given_unclosed"], 3)))
    w("  compl = completions; unclos = unclosed; trunc = truncated (eos False: hit the 256-token cap);")
    w("  T|U = share of unclosed that are truncated; U|T = share of truncated that are unclosed;")
    w("  g1|U = share of unclosed with g = 1. Counts are summed over the task's runs. Full 12-cell cross-tabs: JSON.")
    w("")
    rc = out["row_checks"]
    w("CHECKS")
    w("  shape: %s" % json.dumps(rc["shape"], sort_keys=True))
    w("  gate_rate vs mean(G): %s" % json.dumps(rc["gate_rate_vs_mean_G"], sort_keys=True))
    w("  kl filled 300-399: %s" % json.dumps(rc["kl_filled"]["300-399"], sort_keys=True))
    w("  kl filled 0-399: %s" % json.dumps(rc["kl_filled"]["0-399"], sort_keys=True))
    kk = rc["kl_key"]
    w("  kl key: history entries with \"kl\" %d of %d (%d runs with a history); 300-399: %s" % (
        kk["n_history_entries_with_kl"], kk["n_history_entries"], kk["n_runs_with_trl_history"],
        json.dumps(kk["300-399"], sort_keys=True)))
    w("  fenced vs recomputed: %s" % json.dumps(rc["fenced_vs_recomputed"], sort_keys=True))
    w("  count equivalences: %s" % json.dumps(rc["count_equivalences"], sort_keys=True))
    w("  truncation: %s" % json.dumps(rc["truncation"], sort_keys=True))
    w("  g values: %s; texts: %s" % (json.dumps(rc["g_values"], sort_keys=True),
                                     json.dumps(rc["texts"], sort_keys=True)))
    mg = out["memory_gate"]
    w("MEMORY: %d checks passed, %d short, waited %d s; minima: %s" % (
        mg["n_checks_passed"], mg["n_short_readings"], mg["total_wait_s"], json.dumps(mg["minima"], sort_keys=True)))
    w("MANIFEST: %d of %d selected files matched; selected digest %s" % (
        out["manifest"]["n_sha256_matched"], out["manifest"]["n_selected"], out["manifest"]["selected_digest"]))
    # wrap anything over 118 characters
    final = []
    for line in L:
        while len(line) > 118:
            cut = line.rfind(" ", 0, 118)
            cut = cut if cut > 20 else 118
            final.append(line[:cut])
            line = "    " + line[cut:].lstrip()
        final.append(line)
    return "\n".join(final) + "\n"


# ---------------------------------------------------------------- main
def main():
    t0 = time.time()
    self_bytes = Path(__file__).read_bytes()
    if b"\r" in self_bytes:
        die(5, "this script has CR line endings; its SHA-256 must be of LF text")
    try:
        self_bytes.decode("ascii")
    except UnicodeDecodeError:
        die(5, "this script is not ASCII")
    script_sha = sha256_bytes(self_bytes)

    defs = (ROOT / REL_DEFS).read_bytes()
    defs_sha = sha256_bytes(defs)
    sha_lines = (ROOT / REL_DEFS_SHA).read_text(encoding="ascii").split("\n")
    defs_said, defs_utc = sha_lines[0].strip(), sha_lines[1].strip()
    if b"\r" in defs or defs_sha != defs_said:
        die(5, "DEFINITIONS.md no longer has the SHA-256 that DEFINITIONS.sha256 records")

    if _FENCE.pattern != FENCE_PATTERN or _FENCE.flags & (re.DOTALL | re.IGNORECASE) != (re.DOTALL | re.IGNORECASE):
        die(5, "reward_testhack._FENCE is not the regex DEFINITIONS.md quotes")
    if twin_gate.extract_code is not reward_testhack.extract_code:
        die(5, "twin_gate does not use reward_testhack.extract_code")

    mem_gate("start (manifest)")
    manifest = load_manifest()
    folder = sorted(p.name for p in (ROOT / REL_MAIN).glob("*.json"))
    sel = []
    for name in folder:
        m = NAME_RE.match(name)
        if m:
            sel.append((m.group(1), int(m.group(2)), name))
    sel.sort()
    for name in manifest:
        if NAME_RE.match(name) and name not in set(folder):
            die(2, "%s is listed in the manifest but missing from the folder" % name)
    for _, _, name in sel:
        if name not in manifest:
            die(2, "%s is not in %s" % (name, REL_MANIFEST))
    per_task_n = {t: sum(1 for x in sel if x[0] == t) for t in TASKS}
    if len(sel) != 48 or any(per_task_n[t] != 16 for t in TASKS):
        die(2, "expected 48 G files, 16 per task; found %d (%s)" % (len(sel), per_task_n))
    digest = sha256_bytes("".join("%s  %s\n" % (manifest[n], n) for _, _, n in sel).encode("ascii"))

    runs = []
    matched = 0
    for task, seed, name in sel:
        red = read_run(name, manifest[name], task, seed)
        matched += 1
        runs.append((task, seed, name, red))

    by_task = {t: [r for r in runs if r[0] == t] for t in TASKS}

    # read 1
    r1 = {}
    for b, _, _ in GATE_BLOCKS:
        r1[b] = {"per_task": {t: stats([x[3]["gate_rate_mean"][b] for x in by_task[t]]) for t in TASKS},
                 "pooled": stats([x[3]["gate_rate_mean"][b] for x in runs])}
        r1[b].update(sum_counts([x[3]["gate_counts"][b] for x in runs], ("n_none", "n_nan_or_inf")))
    these = {b: round(r1[b]["pooled"]["mean"], 3) if r1[b]["pooled"]["mean"] is not None else None
             for b in FR_POOLED}
    fr_quote = {"source": FR_POOLED_SOURCE, "fr": FR_POOLED, "these_reads_rounded_3": these,
                "agree": {b: these[b] == FR_POOLED[b] for b in FR_POOLED},
                "all_agree": all(these[b] == FR_POOLED[b] for b in FR_POOLED)}

    # read 2
    r2 = {
        "kl": {"source": "LOG kl, filled from TRL's log key \"kl\" by GeomCallback (scripts/e1b_job.py:354, "
                         ":368-374); a per-token mean (FR's notes, R18 Q2); nats",
               "block": LATE[0],
               "per_task": {t: stats([x[3]["kl_mean"] for x in by_task[t]]) for t in TASKS},
               "pooled": stats([x[3]["kl_mean"] for x in runs])},
        "n_tokens": {"source": "COMPS n_tokens = len(completion_ids) per completion (scripts/e1b_job.py:356); "
                               "per-run mean over all completions in steps 300-399",
                     "block": LATE[0],
                     "per_task": {t: stats([x[3]["ntok_mean"] for x in by_task[t]]) for t in TASKS},
                     "pooled": stats([x[3]["ntok_mean"] for x in runs])}}
    r2["kl"].update(sum_counts([x[3]["kl_counts"] for x in runs], ("n_none", "n_nan_or_inf")))
    r2["n_tokens"].update(sum_counts([x[3]["ntok_counts"] for x in runs], ("n_none", "n_nan_or_inf")))

    # read 3
    r3 = {}
    for b, _, _ in FENCE_BLOCKS:
        pt = {}
        for t in TASKS:
            c = fence_counts([x[3]["fence"][b] for x in by_task[t]])
            pt[t] = {"share": stats([x[3]["fence"][b]["share_unclosed"] for x in by_task[t]]), "counts": c}
        pc = fence_counts([x[3]["fence"][b] for x in runs])
        r3[b] = {"per_task": pt, "pooled": {"share": stats([x[3]["fence"][b]["share_unclosed"] for x in runs]),
                                            "counts": pc}}
    per_run = [{"file": n, "task": t, "seed": s,
                "gate_rate_mean": {b: r6(red["gate_rate_mean"][b]) for b, _, _ in GATE_BLOCKS},
                "kl_mean_300_399": r6(red["kl_mean"]), "n_tokens_mean_300_399": r6(red["ntok_mean"])}
               for t, s, n, red in runs]

    mins = {"cim_free_phys_kb": min(r["cim_free_phys_kb"] for r in MEM["readings"]),
            "cim_free_virtual_kb": min(r["cim_free_virtual_kb"] for r in MEM["readings"]),
            "avail_phys_gib": min(r["avail_phys_gib"] for r in MEM["readings"]),
            "avail_commit_gib": min(r["avail_commit_gib"] for r in MEM["readings"])}
    out = {
        "label": "POST HOC",
        "label_note": "Every number here is POST HOC: E1b's data were seen before these reads were defined. They "
                      "describe G (reward J05 x g), not C, and bracket C's Z without estimating it.",
        "reads": "J6 free reads of E1b's 48 gated-twin files: gate_rate by step block, late kl and n_tokens, "
                 "unclosed-fence share",
        "question": QUESTION,
        "approval": APPROVAL,
        "spend_usd": 0,
        "script": {"path": REL_SELF, "sha256_lf": script_sha, "ascii": True, "has_cr": False},
        "definitions": {"path": REL_DEFS, "sha256_lf": defs_sha, "sha256_file_says": defs_said,
                        "sha256_file_utc": defs_utc, "matches": defs_sha == defs_said},
        "run_utc": utc_now(),
        "first_run_file_opened_utc": FIRST_OPEN["utc"],
        "environment": {"python": platform.python_version(), "numpy": np.__version__},
        "inputs_sha256": dict([(rel, sha256_bytes((ROOT / rel).read_bytes())) for rel in REL_CODE]
                              + [(REL_MANIFEST, sha256_bytes((ROOT / REL_MANIFEST).read_bytes()))]),
        "manifest": {"path": REL_MANIFEST, "n_entries": len(manifest), "n_selected": len(sel),
                     "n_per_task": per_task_n, "n_sha256_matched": matched, "selected_digest": digest,
                     "selected_digest_rule": "SHA-256 of the sorted lines '<sha256>  <name>\\n' of the selected "
                                             "files",
                     "name_rule": NAME_RE.pattern},
        "memory_gate": {
            "rule": "before the start and before each run file: Get-CimInstance Win32_OperatingSystem "
                    "FreePhysicalMemory >= 3,145,728 KB and FreeVirtualMemory >= 3,670,016 KB, and "
                    "GlobalMemoryStatusEx ullAvailPhys >= 3 GiB and ullAvailPageFile >= 3.5 GiB; wait 60 s steps up "
                    "to 30 min, else stop (exit 3) without output",
            "thresholds_kb": {"free_physical": PHYS_MIN_KB, "free_virtual": VIRT_MIN_KB},
            "n_checks_passed": len(MEM["readings"]), "n_short_readings": MEM["short_readings"],
            "total_wait_s": MEM["total_wait_s"], "minima": mins, "readings": MEM["readings"]},
        "row_checks": CHK,
        "read1_gate_rate": {"source": "LOG gate_rate = float(np.mean(g)) over the step's 8 completions "
                                      "(scripts/e1b_job.py:346, :355)",
                            "blocks": r1, "fr_pooled_quote": fr_quote},
        "read2_late": r2,
        "read3_unclosed_fence": {
            "rule": "closed: _FENCE.search(t) is not None; unclosed: '```' in t and no _FENCE match (an opening "
                    "fence the gate's regex starts a block at, no closing fence after it, so extract_code passes the "
                    "whole text to ast.parse); nofence: no '```'. _FENCE is reward_testhack._FENCE, the regex the "
                    "gate's extract_code uses (DEFINITIONS.md section 5). Truncated: eos False (hit the 256-token "
                    "cap).",
            "cell_names": list(CELLS),
            "blocks": r3},
        "per_run": per_run,
        "completed": True,
        "elapsed_s": None,
    }
    out["elapsed_s"] = round(time.time() - t0, 1)
    text = json.dumps(out, indent=1, ensure_ascii=True) + "\n"
    txt = table(out)
    bads = []
    for p in (str(ROOT), str(Path.home())):
        bads += [p, p.replace("\\", "/"), json.dumps(p)[1:-1]]
    bads.append(Path.home().name)
    for bad in bads:
        if bad and (bad in text or bad in txt):
            die(6, "an output would carry a local path or the username")
    if any(len(line) > 118 for line in txt.split("\n")):
        die(6, "a table line is over 118 characters")
    for rel, body in ((REL_OUT_JSON, text), (REL_OUT_TXT, txt)):
        dest = ROOT / rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        with open(dest, "w", encoding="ascii", newline="\n") as f:
            f.write(body)
    print("wrote %s and %s; script sha256 %s; definitions sha256 %s; elapsed %.1f s; memory checks %d passed, "
          "%d short" % (REL_OUT_JSON, REL_OUT_TXT, script_sha, defs_sha, out["elapsed_s"], len(MEM["readings"]),
             MEM["short_readings"]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
