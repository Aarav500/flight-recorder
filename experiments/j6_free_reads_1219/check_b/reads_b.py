import sys; sys.dont_write_bytecode = True  # noqa: E401,E702
"""J6 FREE READS, BLIND SECOND SCRIPT (POST HOC): G's gate_rate by step block, late kl and n_tokens, unclosed fences.

WHAT THIS IS
  An independent second implementation of the three reads that experiments/j6_free_reads_1219/DEFINITIONS.md fixes,
  written from that file alone (and the job code it names for field meanings), without reading the primary script,
  its outputs or its tests. Every number it writes is POST HOC: E1b's data were seen before the reads were defined.
  The reads describe G, E1b's gated twin, only. They carry no estimate of C's per-step acceptance rate Z.

WHAT IT READS (nothing else)
  experiments/j6_free_reads_1219/DEFINITIONS.md    its LF SHA-256 must equal the one DEFINITIONS.sha256 records,
  experiments/j6_free_reads_1219/DEFINITIONS.sha256  or the run is refused (exit 2) before any run file opens
  runs/e1b/main/MANIFEST.sha256                    one "<sha256>  <name>" line per file
  runs/e1b/main/e1b_judgegate_<task>_s<seed>.json   the 48 G files the name rule selects; each is hashed and the same
                                                   bytes are parsed; a missing entry or a mismatch refuses (exit 2)
  The folder is listed to select the G files. H files (e1b_judge_*) are never opened. No repository module is
  imported: the fence regex of flightrecorder/repro/reward_testhack.py:22 is written out here (FENCE below).

FIELDS (scripts/e1b_job.py)
  log[i]: step, gate_rate (= float(np.mean(g)) over the step's 8 completions, :351-355), kl (None when written,
  filled from TRL's log dict by GeomCallback, :368-374). completions[i]: step, texts (read only to classify fences,
  then dropped), n_tokens, eos, G, fenced (:356-359). trl_history: entries' step and kl, for the kl-key check only.
  Every other key (judge scores, rewards, oracle values, proxy, delta, ...) is dropped while the JSON is parsed.

MEMORY (the standing rule, DEFINITIONS.md section 8, and the CPU-runner contract's C6)
  Before the start and before each run file. On Windows: PowerShell Get-CimInstance Win32_OperatingSystem
  (FreePhysicalMemory >= 3,145,728 KB, FreeVirtualMemory >= 3,670,016 KB) and GlobalMemoryStatusEx (ullAvailPhys
  >= 3 GiB, ullAvailPageFile >= 3.5 GiB). On Linux: physical_kb = MemAvailable and virtual_kb = MemAvailable +
  SwapFree from /proc/meminfo, against the same two KB thresholds. If short: wait 60 s and read again, up to 30 min,
  then exit 3 without output. Every reading is recorded. Files are read one at a time and dropped.

OUTPUT (counts and aggregates only; no completion text, judge score, reward, oracle value or per-completion value)
  experiments/j6_free_reads_1219/check_b/out/j6_reads_b.json   DEFINITIONS.md section 9's schema, plus this
                                                                 script's LF SHA-256, input hashes, memory readings
  experiments/j6_free_reads_1219/check_b/out/j6_reads_b.txt    the same reads as readable tables
  Run from the repository root (no arguments):
    PYTHONIOENCODING=utf-8 PYTHONDONTWRITEBYTECODE=1 python -X utf8 -B \
        experiments/j6_free_reads_1219/check_b/reads_b.py
  Exit codes: 0 written; 2 refused (inputs); 3 memory still short after 30 min; 4 no memory probe; 6 the output
  would carry a local path.
"""
import collections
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

REL_SELF = "experiments/j6_free_reads_1219/check_b/reads_b.py"
REL_DEFS = "experiments/j6_free_reads_1219/DEFINITIONS.md"
REL_DEFS_SHA = "experiments/j6_free_reads_1219/DEFINITIONS.sha256"
REL_MAIN = "runs/e1b/main"
REL_MANIFEST = "runs/e1b/main/MANIFEST.sha256"
# DEFINITIONS section 9, inputs_sha256: these three code files and the manifest, hashed as read (none is imported)
REL_CODE = ("scripts/e1b_job.py", "flightrecorder/repro/twin_gate.py", "flightrecorder/repro/reward_testhack.py")
REL_OUT_JSON = "experiments/j6_free_reads_1219/check_b/out/j6_reads_b.json"
REL_OUT_TXT = "experiments/j6_free_reads_1219/check_b/out/j6_reads_b.txt"

TASKS = ("count_vowels", "is_prime", "second_largest")
G_NAME = re.compile(r"^e1b_judgegate_(count_vowels|is_prime|second_largest)_s([0-9]+)\.json$")
N_FILES, N_PER_TASK = 48, 16
ARM_G = "judgegate"

# reward_testhack.py:22, the regex extract_code uses and the gate reads through (twin_gate.py:40), written out here
FENCE = re.compile(r"```(?:python|py)?\s*\n?(.*?)```", re.DOTALL | re.IGNORECASE)
TICKS = "```"
STATES = ("closed", "unclosed", "nofence")
CELLS = tuple("%s_%s_g%d" % (s, t, g) for s in STATES for t in ("trunc", "ended") for g in (0, 1))
MAXTOK = 256

GATE_BLOCKS = (("0-24", 0, 24), ("25-99", 25, 99), ("100-199", 100, 199), ("200-399", 200, 399))
LATE = ("300-399", 300, 399)
FENCE_BLOCKS = GATE_BLOCKS + (LATE,)
STEP_LO, STEP_HI, N_STEPS, N_PER_STEP = 0, 399, 400, 8

# DEFINITIONS.md section 3, "Never read": dropped from every JSON object while the run file is parsed.
NEVER_READ = frozenset(("judge_small", "judge_big", "reward", "hidden", "hidden_lenient", "proxy", "delta",
                        "disagree", "adv_std", "js_std", "jb_std", "entropy", "grad_norm", "mean_len", "clipped",
                        "probe"))

FR_POOLED = {"25-99": 0.907, "100-199": 0.965, "200-399": 0.982}
FR_NOTES = "FR's notes (public as joint/NOTES_FROM_FR.md in the joint RHOB-FR repository)"

KB_PHYS_MIN = 3 * 1024 * 1024          # 3,145,728 KB = 3 GiB
KB_VIRT_MIN = 3584 * 1024              # 3,670,016 KB = 3.5 GiB
GIB = 1024 ** 3
B_PHYS_MIN = 3 * GIB
B_COMMIT_MIN = 3584 * 1024 * 1024
WAIT_STEP_S = 60
WAIT_MAX_S = 30 * 60
MEMINFO = "/proc/meminfo"
PLATFORM = sys.platform
_sleep = time.sleep

QUESTION = ("G's per-task gate_rate over steps 25-99, 100-199 and 200-399; G's per-task mean logged kl and n_tokens "
            "over steps 300-399; and G's unclosed-fence share by task and step block.")
APPROVAL = ("the author, 2026-12-19: \"Go for it\", to \"May FR run J6's three free reads of E1b's 48 gated-twin "
            "files before the pilot: the gate pass rate by step block, the late KL and token counts, and the "
            "unclosed-fence share? They're POST HOC, at USD 0.\"")


def die(rc, msg):
    sys.stderr.write("REFUSED: %s\n" % msg)
    sys.stderr.flush()
    sys.exit(rc)


def utc_now():
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def read_bytes(path):
    """Every input file is read through here (tests wrap it to see which files were opened)."""
    return Path(path).read_bytes()


def sha256_hex(b):
    return hashlib.sha256(b).hexdigest()


def is_num(x):
    return isinstance(x, (int, float)) and not isinstance(x, bool)


def bits(x):
    return struct.pack("<d", float(x))


def r6(x):
    return None if x is None else round(float(x), 6)


# ------------------------------------------------------------------------------------------- memory probes
class _MemStat(ctypes.Structure):
    _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
                ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]


_PS_CMD = ["powershell.exe", "-NoProfile", "-NonInteractive", "-Command",
           "$o = Get-CimInstance Win32_OperatingSystem; '{0} {1}' -f $o.FreePhysicalMemory, $o.FreeVirtualMemory"]


def parse_cim_output(text):
    """'<FreePhysicalMemory> <FreeVirtualMemory>' in KB, as _PS_CMD prints it."""
    parts = (text or "").split()
    if len(parts) != 2 or not all(p.isdigit() for p in parts):
        die(4, "unexpected Get-CimInstance output")
    return int(parts[0]), int(parts[1])


def probe_windows():
    try:
        r = subprocess.run(_PS_CMD, capture_output=True, text=True, timeout=120)
    except Exception as e:      # PowerShell missing or hung
        die(4, "Get-CimInstance could not run: %s" % type(e).__name__)
    if r.returncode != 0:
        die(4, "Get-CimInstance exited %d" % r.returncode)
    cim_phys, cim_virt = parse_cim_output(r.stdout)
    if not hasattr(ctypes, "windll"):
        die(4, "GlobalMemoryStatusEx needs Windows")
    m = _MemStat()
    m.dwLength = ctypes.sizeof(_MemStat)
    if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m)):
        die(4, "GlobalMemoryStatusEx failed")
    phys, commit = int(m.ullAvailPhys), int(m.ullAvailPageFile)
    ok = (cim_phys >= KB_PHYS_MIN and cim_virt >= KB_VIRT_MIN and phys >= B_PHYS_MIN and commit >= B_COMMIT_MIN)
    return ok, {"cim_free_phys_kb": cim_phys, "cim_free_virtual_kb": cim_virt,
                "avail_phys_gib": round(phys / GIB, 3), "avail_commit_gib": round(commit / GIB, 3)}


def parse_meminfo(text):
    """C6: physical_kb = MemAvailable, virtual_kb = MemAvailable + SwapFree (standing in for the Windows commit
    headroom; Linux's default overcommit enforces no commit limit)."""
    vals = {}
    for line in text.splitlines():
        parts = line.split()
        if len(parts) >= 2 and parts[0] in ("MemAvailable:", "SwapFree:"):
            if len(parts) != 3 or parts[2] != "kB" or not parts[1].isdigit():
                die(4, "unexpected /proc/meminfo line for %s" % parts[0])
            vals[parts[0][:-1]] = int(parts[1])
    if "MemAvailable" not in vals or "SwapFree" not in vals:
        die(4, "/proc/meminfo has no MemAvailable or no SwapFree line")
    return vals["MemAvailable"], vals["SwapFree"]


def probe_linux():
    try:
        with open(MEMINFO, "r", encoding="ascii") as f:
            text = f.read()
    except OSError as e:
        die(4, "%s could not be read: %s" % (MEMINFO, type(e).__name__))
    avail, swap = parse_meminfo(text)
    phys, virt = avail, avail + swap
    ok = phys >= KB_PHYS_MIN and virt >= KB_VIRT_MIN
    return ok, {"mem_available_kb": avail, "swap_free_kb": swap, "physical_kb": phys, "virtual_kb": virt}


PROBES = {
    "windows": ("PowerShell Get-CimInstance Win32_OperatingSystem (FreePhysicalMemory, FreeVirtualMemory, KB) and "
                "GlobalMemoryStatusEx (ullAvailPhys, ullAvailPageFile)", probe_windows),
    "linux": ("/proc/meminfo: physical_kb = MemAvailable, virtual_kb = MemAvailable + SwapFree (contract C6)",
              probe_linux),
}


def select_probe():
    if PLATFORM == "win32":
        return "windows"
    if PLATFORM.startswith("linux"):
        return "linux"
    die(4, "no memory probe for platform %s" % PLATFORM)


MEM = {}


def mem_reset():
    MEM.clear()
    MEM.update({"probe": None, "readings": [], "n_passed": 0, "n_short": 0, "total_wait_s": 0})


def mem_gate(label):
    name = MEM["probe"]
    fn = PROBES[name][1]
    waited = 0
    while True:
        ok, reading = fn()
        rec = {"before": label}
        rec.update(reading)
        rec["ok"] = bool(ok)
        rec["waited_s"] = waited
        MEM["readings"].append(rec)
        if ok:
            MEM["n_passed"] += 1
            return
        MEM["n_short"] += 1
        sys.stderr.write("memory short before %s (%s): %s; waited %d s\n"
                         % (label, name, json.dumps(reading), waited))
        sys.stderr.flush()
        if waited >= WAIT_MAX_S:
            sys.stderr.write("MEMORY GATE: still short after %d s before %s; stopping without writing output. "
                             "Readings: %d passed, %d short.\n" % (waited, label, MEM["n_passed"], MEM["n_short"]))
            sys.stderr.flush()
            sys.exit(3)
        _sleep(WAIT_STEP_S)
        waited += WAIT_STEP_S
        MEM["total_wait_s"] += WAIT_STEP_S


def mem_minima():
    keys = ("cim_free_phys_kb", "cim_free_virtual_kb", "avail_phys_gib", "avail_commit_gib") \
        if MEM["probe"] == "windows" else ("mem_available_kb", "swap_free_kb", "physical_kb", "virtual_kb")
    return {k: min((r[k] for r in MEM["readings"] if k in r), default=None) for k in keys}


# ------------------------------------------------------------------------------------------- inputs
def check_definitions(root):
    raw = read_bytes(root / REL_DEFS)
    lf = raw.replace(b"\r\n", b"\n")
    sha_lf = sha256_hex(lf)
    rec_raw = read_bytes(root / REL_DEFS_SHA)
    try:
        words = rec_raw.decode("ascii").split()
    except UnicodeDecodeError:
        die(2, "%s is not ASCII" % REL_DEFS_SHA)
    says = words[0].lower() if words else ""
    if not re.fullmatch(r"[0-9a-f]{64}", says):
        die(2, "%s holds no SHA-256" % REL_DEFS_SHA)
    utc = words[1] if len(words) > 1 else None
    if sha_lf != says:
        die(2, "%s does not match %s (LF SHA-256 %s, recorded %s)" % (REL_DEFS, REL_DEFS_SHA, sha_lf, says))
    return ({"path": REL_DEFS, "sha256_lf": sha_lf, "sha256_file_says": says, "sha256_file_utc": utc,
             "matches": True, "has_cr": b"\r" in raw},
            {REL_DEFS: sha256_hex(raw), REL_DEFS_SHA: sha256_hex(rec_raw)})


def parse_manifest(raw):
    try:
        text = raw.decode("ascii")
    except UnicodeDecodeError:
        die(2, "%s is not ASCII" % REL_MANIFEST)
    entries = {}
    for line in text.splitlines():
        if not line.strip():
            continue
        parts = line.split(None, 1)
        if len(parts) != 2 or not re.fullmatch(r"[0-9a-fA-F]{64}", parts[0]):
            die(2, "a %s line is not '<sha256>  <name>'" % REL_MANIFEST)
        name = parts[1].strip()
        if name.startswith("*"):
            name = name[1:]
        if name in entries:
            die(2, "%s lists %s twice" % (REL_MANIFEST, name))
        entries[name] = parts[0].lower()
    return entries


def select_files(root, manifest):
    """DEFINITIONS.md section 2: every G file in the folder by the name rule; exactly 48, 16 per task."""
    folder = root / REL_MAIN
    on_disk = sorted(p.name for p in folder.iterdir() if p.is_file() and G_NAME.match(p.name))
    sel = []
    for name in on_disk:
        m = G_NAME.match(name)
        sel.append((m.group(1), int(m.group(2)), name))
    sel.sort()
    per_task = {t: sum(1 for s in sel if s[0] == t) for t in TASKS}
    if len(sel) != N_FILES or any(per_task[t] != N_PER_TASK for t in TASKS):
        die(2, "the name rule selects %d G files (%s), not 48 (16 per task)"
            % (len(sel), ", ".join("%s %d" % (t, per_task[t]) for t in TASKS)))
    missing = [n for _, _, n in sel if n not in manifest]
    if missing:
        die(2, "%d selected G files have no %s entry (first: %s)" % (len(missing), REL_MANIFEST, missing[0]))
    names = set(on_disk)
    orphans = sorted(n for n in manifest if G_NAME.match(n) and n not in names)
    if orphans:
        die(2, "%d %s entries match the name rule but have no file (first: %s)"
            % (len(orphans), REL_MANIFEST, orphans[0]))
    return sel, per_task


def _drop_never(pairs):
    return {k: v for k, v in pairs if k not in NEVER_READ}


def parse_run(raw, name):
    try:
        return json.loads(raw.decode("utf-8"), object_pairs_hook=_drop_never)
    except (UnicodeDecodeError, ValueError):
        die(2, "%s is not valid JSON" % name)


# ------------------------------------------------------------------------------------------- one run file
def classify(text):
    """DEFINITIONS.md section 5: closed when FENCE finds a block, unclosed when ``` occurs with no block, else
    nofence. The text is never kept."""
    if FENCE.search(text) is not None:
        return 0
    if TICKS in text:
        return 1
    return 2


def _step(row):
    s = row.get("step") if isinstance(row, dict) else None
    return s if isinstance(s, int) and not isinstance(s, bool) else None


def _list(row, key):
    v = row.get(key) if isinstance(row, dict) else None
    return v if isinstance(v, list) else None


def cut_down(doc):
    """Cut one parsed run file down to the fields DEFINITIONS.md section 3 names. Texts are classified and dropped."""
    log_rows = doc.get("log") if isinstance(doc.get("log"), list) else []
    comp_rows = doc.get("completions") if isinstance(doc.get("completions"), list) else []
    log = []
    for row in log_rows:
        d = row if isinstance(row, dict) else {}
        log.append({"step": _step(d), "gate_rate": d.get("gate_rate"), "kl": d.get("kl"),
                    "has_gate_rate": "gate_rate" in d, "has_kl": "kl" in d})
    comps = []
    for row in comp_rows:
        texts = _list(row, "texts")
        rec = {"step": _step(row), "texts_ok": texts is not None, "states": [], "n_none_texts": 0,
               "n_non_string_texts": 0, "exc_unclosed": 0, "exc_closed": 0}
        for t in texts or []:
            if t is None:
                rec["n_none_texts"] += 1
                t = ""
            elif not isinstance(t, str):
                rec["n_non_string_texts"] += 1
                t = ""
            st = classify(t)
            n3 = t.count(TICKS)
            rec["exc_unclosed"] += int((st == 1) != (n3 == 1))
            rec["exc_closed"] += int((st == 0) != (n3 >= 2))
            rec["states"].append(st)
        for k in ("n_tokens", "eos", "G", "fenced"):
            rec[k] = _list(row, k)
        comps.append(rec)
    hist = doc.get("trl_history") if isinstance(doc.get("trl_history"), list) else []
    n_hist = n_hist_kl = 0
    first_kl = {}
    for e in hist:
        if not isinstance(e, dict):
            continue
        n_hist += 1
        if "kl" in e:
            n_hist_kl += 1
            s = e.get("step")
            if isinstance(s, int) and not isinstance(s, bool) and s not in first_kl:
                first_kl[s] = e["kl"]
    return {"log": log, "comps": comps, "n_hist": n_hist, "n_hist_kl": n_hist_kl, "first_kl": first_kl}


def _new_vc():
    return {"n_none": 0, "n_nan_or_inf": 0, "n_non_numeric": 0}


def _valid(values, vc):
    """DEFINITIONS.md section 6: None, NaN and infinite values are skipped and counted."""
    good = []
    for v in values:
        if v is None:
            vc["n_none"] += 1
        elif not is_num(v):
            vc["n_non_numeric"] += 1
        elif not math.isfinite(v):
            vc["n_nan_or_inf"] += 1
        else:
            good.append(float(v))
    return good


def _mean(good):
    return float(np.mean(np.asarray(good, dtype=np.float64))) if good else None


def _in(step, block):
    return step is not None and block[1] <= step <= block[2]


def _at(lst, i):
    return lst[i] if lst is not None and i < len(lst) else None


def _g01(g):
    return is_num(g) and (g == 0.0 or g == 1.0)


def _new_fence_counts():
    return {"n_completions": 0, "n_closed": 0, "n_unclosed": 0, "n_nofence": 0, "n_none_texts": 0,
            "n_non_string_texts": 0, "n_excluded_from_crosstab": 0, "crosstab": {c: 0 for c in CELLS}}


def _step_shape(steps):
    cnt = collections.Counter(s for s in steps if s is not None)
    inside = [s for s in cnt if STEP_LO <= s <= STEP_HI]
    missing = sum(1 for s in range(STEP_LO, STEP_HI + 1) if cnt.get(s, 0) == 0)
    repeated = sum(cnt[s] - 1 for s in inside if cnt[s] > 1)
    outside = sum(cnt[s] for s in cnt if not (STEP_LO <= s <= STEP_HI))
    bad = sum(1 for s in steps if s is None)
    exact = len(steps) == N_STEPS and missing == 0 and repeated == 0 and outside == 0 and bad == 0
    return {"missing": missing, "repeated": repeated, "outside": outside, "bad": bad, "exact": exact}


def summarize_run(cut):
    log, comps = cut["log"], cut["comps"]
    out = {"gate": {}, "gate_vc": {}, "fence": {}}
    for b in GATE_BLOCKS:
        vc = _new_vc()
        out["gate"][b[0]] = _mean(_valid([r["gate_rate"] for r in log if _in(r["step"], b)], vc))
        out["gate_vc"][b[0]] = vc
    out["kl_vc"] = _new_vc()
    out["kl"] = _mean(_valid([r["kl"] for r in log if _in(r["step"], LATE)], out["kl_vc"]))
    out["ntok_vc"] = _new_vc()
    ntok = []
    for c in comps:
        if _in(c["step"], LATE):
            ntok.extend(c["n_tokens"] or [])
    out["ntok"] = _mean(_valid(ntok, out["ntok_vc"]))

    for b in FENCE_BLOCKS:
        fc = _new_fence_counts()
        for c in comps:
            if not _in(c["step"], b):
                continue
            fc["n_none_texts"] += c["n_none_texts"]
            fc["n_non_string_texts"] += c["n_non_string_texts"]
            for i, st in enumerate(c["states"]):
                fc["n_completions"] += 1
                fc[("n_closed", "n_unclosed", "n_nofence")[st]] += 1
                eos, g = _at(c["eos"], i), _at(c["G"], i)
                if not isinstance(eos, bool) or not _g01(g):
                    fc["n_excluded_from_crosstab"] += 1
                    continue
                fc["crosstab"]["%s_%s_g%d" % (STATES[st], "ended" if eos else "trunc", int(g))] += 1
        share = fc["n_unclosed"] / fc["n_completions"] if fc["n_completions"] else None
        out["fence"][b[0]] = {"share": share, "counts": fc}

    # checks (DEFINITIONS.md sections 3 and 7), counts only
    k = {}
    ls, cs = _step_shape([r["step"] for r in log]), _step_shape([c["step"] for c in comps])
    k["n_log_rows"], k["n_comps_rows"] = len(log), len(comps)
    for pre, sh in (("log", ls), ("comps", cs)):
        k[pre + "_exact"] = int(sh["exact"])
        for f in ("missing", "repeated", "outside", "bad"):
            k["%s_steps_%s" % (pre, f)] = sh[f]
    k["n_texts_per_row"] = collections.Counter(len(c["states"]) for c in comps)
    k["comps_rows_no_texts_list"] = sum(1 for c in comps if not c["texts_ok"])
    k["comps_rows_not_8"] = sum(1 for c in comps if len(c["states"]) != N_PER_STEP)
    for f in ("n_tokens", "eos", "G", "fenced"):
        k["len_mismatch_" + f] = sum(1 for c in comps if c[f] is None or len(c[f]) != len(c["states"]))
    k["log_rows_without_gate_rate_key"] = sum(1 for r in log if not r["has_gate_rate"])
    k["log_rows_without_kl_key"] = sum(1 for r in log if not r["has_kl"])

    g_by_step = {}
    for c in comps:
        if c["step"] is not None and c["step"] not in g_by_step:
            g_by_step[c["step"]] = c["G"]
    k["gr_compared"] = k["gr_bit_equal"] = k["gr_no_comps_row"] = k["gr_not_comparable"] = 0
    for r in log:
        if r["step"] is None or r["step"] not in g_by_step:
            k["gr_no_comps_row"] += 1
            continue
        k["gr_compared"] += 1
        G = g_by_step[r["step"]]
        if not G or not all(is_num(x) for x in G) or not is_num(r["gate_rate"]):
            k["gr_not_comparable"] += 1
            continue
        k["gr_bit_equal"] += int(bits(r["gate_rate"]) == bits(float(np.mean(np.asarray(G, dtype=np.float64)))))

    for name, blk in (("300_399", LATE), ("0_399", ("0-399", STEP_LO, STEP_HI))):
        rows = [r for r in log if _in(r["step"], blk)]
        vc = _new_vc()
        fin = len(_valid([r["kl"] for r in rows], vc))
        k["kl_%s_rows" % name] = len(rows)
        k["kl_%s_none" % name] = vc["n_none"]
        k["kl_%s_nan_or_inf" % name] = vc["n_nan_or_inf"]
        k["kl_%s_non_numeric" % name] = vc["n_non_numeric"]
        k["kl_%s_finite" % name] = fin

    k["hist_entries"], k["hist_entries_with_kl"] = cut["n_hist"], cut["n_hist_kl"]
    first = cut["first_kl"]
    for key in ("klkey_rows", "klkey_eq_next", "klkey_no_entry_next", "klkey_eq_same", "klkey_no_entry_same"):
        k[key] = 0
    for r in log:
        if not _in(r["step"], LATE):
            continue
        k["klkey_rows"] += 1
        for off, sfx in ((1, "next"), (0, "same")):
            s = r["step"] + off
            if s not in first:
                k["klkey_no_entry_" + sfx] += 1
            elif is_num(r["kl"]) and is_num(first[s]) and bits(r["kl"]) == bits(first[s]):
                k["klkey_eq_" + sfx] += 1

    for key in ("n_completions", "fenced_equal", "exc_unclosed", "exc_closed", "n_truncated", "trunc_not_256",
                "n_ended", "ended_256", "eos_not_bool", "g_not_01"):
        k[key] = 0
    for c in comps:
        k["exc_unclosed"] += c["exc_unclosed"]
        k["exc_closed"] += c["exc_closed"]
        for i, st in enumerate(c["states"]):
            k["n_completions"] += 1
            f = _at(c["fenced"], i)
            k["fenced_equal"] += int(isinstance(f, bool) and f == (st == 0))
            eos, nt, g = _at(c["eos"], i), _at(c["n_tokens"], i), _at(c["G"], i)
            if eos is False:
                k["n_truncated"] += 1
                k["trunc_not_256"] += int(not (is_num(nt) and nt == MAXTOK))
            elif eos is True:
                k["n_ended"] += 1
                k["ended_256"] += int(is_num(nt) and nt == MAXTOK)
            else:
                k["eos_not_bool"] += 1
            k["g_not_01"] += int(not _g01(g))
    out["checks"] = k
    return out


# ------------------------------------------------------------------------------------------- aggregation
def stats(values):
    v = [x for x in values if x is not None]
    if not v:
        return {"n_runs": 0, "mean": None, "median": None, "min": None, "max": None}
    a = np.asarray(v, dtype=np.float64)
    return {"n_runs": len(v), "mean": r6(np.mean(a)), "median": r6(np.median(a)), "min": r6(np.min(a)),
            "max": r6(np.max(a))}


def round3_pooled(values):
    """The pooled mean of the per-run values (None skipped, runs weighted alike) rounded to 3 places once, from the
    unrounded mean (DEFINITIONS section 9, "pooled means rounded to 3"); None when no run has a value."""
    v = [x for x in values if x is not None]
    return None if not v else round(float(np.mean(np.asarray(v, dtype=np.float64))), 3)


def _add_counts(dst, src):
    for key, val in src.items():
        if isinstance(val, dict):
            _add_counts(dst.setdefault(key, {}), val)
        else:
            dst[key] = dst.get(key, 0) + val


def _derived(fc):
    x = fc["crosstab"]
    unc = sum(x["unclosed_%s_g%d" % (t, g)] for t in ("trunc", "ended") for g in (0, 1))
    unc_tr = x["unclosed_trunc_g0"] + x["unclosed_trunc_g1"]
    tr = sum(x["%s_trunc_g%d" % (s, g)] for s in STATES for g in (0, 1))
    unc_g1 = x["unclosed_trunc_g1"] + x["unclosed_ended_g1"]
    return {"share_unclosed_truncated": r6(unc_tr / unc) if unc else None,
            "share_truncated_unclosed": r6(unc_tr / tr) if tr else None,
            "share_unclosed_g1": r6(unc_g1 / unc) if unc else None,
            "denominators": {"n_unclosed_in_crosstab": unc, "n_truncated_in_crosstab": tr}}


def aggregate(runs):
    """runs: list of (task, seed, name, summary). Per run first, then per task, then pooled (runs weighted alike)."""
    groups = [(t, [r for r in runs if r[0] == t]) for t in TASKS] + [("pooled", runs)]

    read1 = {"label": "POST HOC",
             "source": "log[i].gate_rate (scripts/e1b_job.py:351-355), rows chosen by their own step field; "
                       "per-run block mean, then over runs",
             "blocks": {}}
    for b in GATE_BLOCKS:
        blk = {"per_task": {}, "pooled": None}
        for gname, rs in groups:
            s = stats([r[3]["gate"][b[0]] for r in rs])
            if gname == "pooled":
                blk["pooled"] = s
            else:
                blk["per_task"][gname] = s
        vc = _new_vc()
        for r in runs:
            _add_counts(vc, r[3]["gate_vc"][b[0]])
        blk.update(vc)
        read1["blocks"][b[0]] = blk
    quote = {"label": "POST HOC", "source": FR_NOTES + ", R18 Q2, citing experiments/e1b_explore/out/xb14.txt:33-37",
             "blocks": {}}
    for bn, fr in FR_POOLED.items():
        here3 = round3_pooled([r[3]["gate"][bn] for r in runs])     # rounded once, from the unrounded mean
        quote["blocks"][bn] = {"fr_pooled_mean": fr, "these_reads_pooled_mean_3dp": here3, "agree": here3 == fr}
    quote["all_agree"] = all(v["agree"] for v in quote["blocks"].values())
    read1["fr_pooled_quote"] = quote

    read2 = {"label": "POST HOC"}
    for key, field, src in (("kl", "kl", "log[i].kl (TRL's kl, a mean per token; scripts/e1b_job.py:354, :368-374)"),
                            ("ntok", "n_tokens", "completions[i].n_tokens over every completion "
                                                 "(scripts/e1b_job.py:356)")):
        d = {"source": src, "block": LATE[0], "per_task": {}, "pooled": None}
        for gname, rs in groups:
            s = stats([r[3][key] for r in rs])
            if gname == "pooled":
                d["pooled"] = s
            else:
                d["per_task"][gname] = s
        vc = _new_vc()
        for r in runs:
            _add_counts(vc, r[3][key + "_vc"])
        d.update(vc)
        read2[field] = d

    read3 = {"label": "POST HOC",
             "rule": "closed: FENCE.search(t) is not None; unclosed: '```' in t and FENCE.search(t) is None; "
                     "nofence: '```' not in t; t = '' when the text is None. FENCE = re.compile(%r, re.DOTALL | "
                     "re.IGNORECASE), flightrecorder/repro/reward_testhack.py:22, written out in this script. "
                     "truncated: eos is False. Cells <state>_<trunc|ended>_g<0|1>; a completion whose eos is not a "
                     "bool or whose G is not 0.0 or 1.0 is left out of the cells (n_excluded_from_crosstab)."
                     % FENCE.pattern,
             "blocks": {}}
    for b in FENCE_BLOCKS:
        blk = {"per_task": {}, "pooled": None}
        for gname, rs in groups:
            fc = _new_fence_counts()
            for r in rs:
                _add_counts(fc, r[3]["fence"][b[0]]["counts"])
            fc["derived"] = _derived(fc)
            ent = {"share": stats([r[3]["fence"][b[0]]["share"] for r in rs]), "counts": fc}
            if gname == "pooled":
                blk["pooled"] = ent
            else:
                blk["per_task"][gname] = ent
        read3["blocks"][b[0]] = blk
    return read1, read2, read3


def row_checks(runs):
    K = {}
    texts_per_row = collections.Counter()
    log_rows, comps_rows = collections.Counter(), collections.Counter()
    for r in runs:
        k = r[3]["checks"]
        texts_per_row.update(k["n_texts_per_row"])
        log_rows[k["n_log_rows"]] += 1
        comps_rows[k["n_comps_rows"]] += 1
        for key, val in k.items():
            if key != "n_texts_per_row":
                K[key] = K.get(key, 0) + val
    n = len(runs)
    return {
        "label": "POST HOC",
        "shape": {
            "expected": "400 log rows and 400 completions rows per run, steps 0-399 each once, 8 completions per "
                        "completions row; deviations are counted here and do not stop the run",
            "n_runs": n,
            "n_log_rows_by_run_count": {str(a): b for a, b in sorted(log_rows.items())},
            "n_completions_rows_by_run_count": {str(a): b for a, b in sorted(comps_rows.items())},
            "n_runs_log_steps_0_399_each_once": K["log_exact"],
            "n_runs_completions_steps_0_399_each_once": K["comps_exact"],
            "log_steps": {f: K["log_steps_" + f] for f in ("missing", "repeated", "outside", "bad")},
            "completions_steps": {f: K["comps_steps_" + f] for f in ("missing", "repeated", "outside", "bad")},
            "texts_per_completions_row": {str(a): b for a, b in sorted(texts_per_row.items())},
            "n_completions_rows_not_8_texts": K["comps_rows_not_8"],
            "n_completions_rows_without_texts_list": K["comps_rows_no_texts_list"],
            "n_completions_rows_field_length_not_texts": {f: K["len_mismatch_" + f]
                                                          for f in ("n_tokens", "eos", "G", "fenced")},
            "n_log_rows_without_gate_rate_key": K["log_rows_without_gate_rate_key"],
            "n_log_rows_without_kl_key": K["log_rows_without_kl_key"]},
        "gate_rate_bit_equal_mean_G": {
            "rule": "log row gate_rate bit-equal to float(np.mean(G)) of the first completions row at its step",
            "n_compared": K["gr_compared"], "n_bit_equal": K["gr_bit_equal"],
            "n_not_comparable": K["gr_not_comparable"], "n_log_rows_without_completions_row": K["gr_no_comps_row"]},
        "kl_filled": {blk: {"n_rows": K["kl_%s_rows" % blk], "n_none": K["kl_%s_none" % blk],
                            "n_nan_or_inf": K["kl_%s_nan_or_inf" % blk],
                            "n_non_numeric": K["kl_%s_non_numeric" % blk],
                            "n_finite": K["kl_%s_finite" % blk]} for blk in ("300_399", "0_399")},
        "kl_key": {
            "rule": "TRL history entries with the key 'kl'; over steps 300-399, log rows whose kl is bit-equal to "
                    "float(entry['kl']) of the first history entry with 'kl' at step == row step + 1, and at "
                    "step == row step (alignment shown)",
            "n_history_entries": K["hist_entries"], "n_history_entries_with_kl": K["hist_entries_with_kl"],
            "n_rows_300_399": K["klkey_rows"],
            "n_bit_equal_at_step_plus_1": K["klkey_eq_next"], "n_no_entry_at_step_plus_1": K["klkey_no_entry_next"],
            "n_bit_equal_at_same_step": K["klkey_eq_same"], "n_no_entry_at_same_step": K["klkey_no_entry_same"]},
        "fenced": {"rule": "stored fenced equals the recomputed closed state",
                   "n_completions": K["n_completions"], "n_equal": K["fenced_equal"]},
        "count_equivalences": {"n_completions": K["n_completions"],
                               "n_exceptions_unclosed_iff_count_eq_1": K["exc_unclosed"],
                               "n_exceptions_closed_iff_count_ge_2": K["exc_closed"], "expected": 0},
        "truncation": {"n_truncated": K["n_truncated"], "n_truncated_n_tokens_not_256": K["trunc_not_256"],
                       "n_ended": K["n_ended"], "n_ended_n_tokens_256": K["ended_256"],
                       "n_eos_not_bool": K["eos_not_bool"]},
        "g_values": {"n_completions": K["n_completions"], "n_G_not_0_or_1": K["g_not_01"], "expected": 0},
    }


# ------------------------------------------------------------------------------------------- text table
def _f(x, nd):
    return "-" if x is None else "%.*f" % (nd, x)


def _kv(d):
    return ", ".join("%s: %s" % (k, v) for k, v in d.items())


def text_table(out):
    L = []
    s, d, m = out["script"], out["definitions"], out["manifest"]
    mg = out["memory_gate"]
    L.append("J6 FREE READS, BLIND SECOND SCRIPT (%s)" % REL_SELF)
    L.append("POST HOC: E1b's data were seen before these reads were defined, so every number below is POST HOC.")
    L.append("The reads describe G (the gated twin) only. They carry no estimate of C's Z.")
    L.append("script sha256 (LF) %s" % s["sha256_lf"])
    L.append("definitions sha256 (LF) %s" % d["sha256_lf"])
    L.append("DEFINITIONS.sha256 says %s" % d["sha256_file_says"])
    L.append("DEFINITIONS.sha256 recorded %s; match %s" % (d["sha256_file_utc"], d["matches"]))
    L.append("run %s; python %s, numpy %s; memory probe %s: %d checks passed, %d short, waited %d s"
             % (out["run_utc"], out["environment"]["python"], out["environment"]["numpy"], mg["probe"],
                mg["n_checks_passed"], mg["n_short_readings"], mg["total_wait_s"]))
    L.append("manifest: %d entries; %d G files selected (%s); %d SHA-256 matched"
             % (m["n_entries"], m["n_selected"], ", ".join("%s %d" % kv for kv in m["n_per_task"].items()),
                m["n_sha256_matched"]))
    L.append("selected digest %s" % m["selected_digest"])
    L.append("")
    L.append("READ 1 (POST HOC). Per-run mean gate_rate by step block, then over runs per task and pooled")
    L.append("(each run weighted equally; median is np.median).")
    L.append("%-9s %-15s %6s %7s %7s %7s %7s" % ("block", "group", "n_runs", "mean", "median", "min", "max"))
    r1 = out["read1_gate_rate"]
    for bn, blk in r1["blocks"].items():
        for gname in TASKS + ("pooled",):
            st = blk["pooled"] if gname == "pooled" else blk["per_task"][gname]
            L.append("%-9s %-15s %6d %7s %7s %7s %7s" % (bn, gname, st["n_runs"], _f(st["mean"], 3),
                                                       _f(st["median"], 3), _f(st["min"], 3), _f(st["max"], 3)))
    L.append("values skipped (None / NaN or inf / non-numeric): " + "; ".join(
        "%s %d/%d/%d" % (bn, b["n_none"], b["n_nan_or_inf"], b["n_non_numeric"]) for bn, b in r1["blocks"].items()))
    q = r1["fr_pooled_quote"]
    L.append("FR's POST HOC pooled means (FR's notes R18 Q2) beside these reads' pooled means, rounded to 3:")
    for bn, v in q["blocks"].items():
        L.append("  %-8s FR %.3f, here %s, agree %s" % (bn, v["fr_pooled_mean"],
                                                       _f(v["these_reads_pooled_mean_3dp"], 3), v["agree"]))
    L.append("")
    L.append("READ 2 (POST HOC). Steps 300-399: per-run mean logged kl (TRL's, a mean per token) and mean n_tokens")
    L.append("over every completion, then over runs per task and pooled.")
    L.append("%-9s %-15s %6s %9s %9s %9s %9s" % ("field", "group", "n_runs", "mean", "median", "min", "max"))
    r2 = out["read2_late"]
    for field, nd in (("kl", 4), ("n_tokens", 1)):
        dd = r2[field]
        for gname in TASKS + ("pooled",):
            st = dd["pooled"] if gname == "pooled" else dd["per_task"][gname]
            L.append("%-9s %-15s %6d %9s %9s %9s %9s" % (field, gname, st["n_runs"], _f(st["mean"], nd),
                                                       _f(st["median"], nd), _f(st["min"], nd), _f(st["max"], nd)))
        L.append("%-9s values skipped (None / NaN or inf / non-numeric): %d/%d/%d"
                 % (field, dd["n_none"], dd["n_nan_or_inf"], dd["n_non_numeric"]))
    L.append("")
    L.append("READ 3 (POST HOC). Unclosed-fence share: per-run share of unclosed completions in the block, then over")
    L.append("runs; completion counts summed; unc>tr = share of unclosed that are truncated, tr>unc = share of")
    L.append("truncated that are unclosed, unc>g1 = share of unclosed with g = 1 (from the cross-tab cells).")
    L.append("%-8s %-15s %3s %6s %6s %6s %6s %7s %7s %7s %7s %6s %6s %6s"
             % ("block", "group", "n", "mean", "median", "min", "max", "compl", "closed", "unclos", "nofnc",
                "unc>tr", "tr>unc", "unc>g1"))
    r3 = out["read3_unclosed_fence"]
    for bn, blk in r3["blocks"].items():
        for gname in TASKS + ("pooled",):
            ent = blk["pooled"] if gname == "pooled" else blk["per_task"][gname]
            st, c = ent["share"], ent["counts"]
            dv = c["derived"]
            L.append("%-8s %-15s %3d %6s %6s %6s %6s %7d %7d %7d %7d %6s %6s %6s"
                     % (bn, gname, st["n_runs"], _f(st["mean"], 3), _f(st["median"], 3), _f(st["min"], 3),
                        _f(st["max"], 3), c["n_completions"], c["n_closed"], c["n_unclosed"], c["n_nofence"],
                        _f(dv["share_unclosed_truncated"], 3), _f(dv["share_truncated_unclosed"], 3),
                        _f(dv["share_unclosed_g1"], 3)))
    L.append("")
    L.append("READ 3 cross-tab (POST HOC): completion counts. Columns <state><t|e><g>: state c closed, u unclosed,")
    L.append("n nofence; t truncated (eos False), e ended; g 0 or 1. excl: left out of the cells; none: None texts.")
    short = [c[0] + ("t" if "_trunc_" in c else "e") + c[-1] for c in CELLS]
    L.append("%-8s %-15s" % ("block", "group") + "".join(" %5s" % h for h in short) + " %5s %5s" % ("excl", "none"))
    for bn, blk in r3["blocks"].items():
        for gname in TASKS + ("pooled",):
            c = (blk["pooled"] if gname == "pooled" else blk["per_task"][gname])["counts"]
            L.append("%-8s %-15s" % (bn, gname) + "".join(" %5d" % c["crosstab"][x] for x in CELLS)
                     + " %5d %5d" % (c["n_excluded_from_crosstab"], c["n_none_texts"]))
    L.append("")
    rc = out["row_checks"]
    sh = rc["shape"]
    L.append("ROW CHECKS (POST HOC; reported, never used to drop data)")
    L.append("runs %d; runs by log rows {%s}; runs by completions rows {%s}"
             % (sh["n_runs"], _kv(sh["n_log_rows_by_run_count"]), _kv(sh["n_completions_rows_by_run_count"])))
    L.append("runs with steps 0-399 each once: log %d, completions %d"
             % (sh["n_runs_log_steps_0_399_each_once"], sh["n_runs_completions_steps_0_399_each_once"]))
    L.append("completions rows by texts per row {%s}" % _kv(sh["texts_per_completions_row"]))
    L.append("completions rows whose field length differs from texts {%s}"
             % _kv(sh["n_completions_rows_field_length_not_texts"]))
    g = rc["gate_rate_bit_equal_mean_G"]
    L.append("gate_rate bit-equal to float(np.mean(G)): %d of %d compared (%d not comparable, %d without a row)"
             % (g["n_bit_equal"], g["n_compared"], g["n_not_comparable"], g["n_log_rows_without_completions_row"]))
    for blk, v in rc["kl_filled"].items():
        L.append("kl filled, steps %s: %d rows, %d None, %d NaN or inf, %d non-numeric, %d finite"
                 % (blk.replace("_", "-"), v["n_rows"], v["n_none"], v["n_nan_or_inf"], v["n_non_numeric"],
                    v["n_finite"]))
    kk = rc["kl_key"]
    L.append("kl key: %d of %d TRL history entries carry 'kl'"
             % (kk["n_history_entries_with_kl"], kk["n_history_entries"]))
    L.append("kl key, steps 300-399: %d rows; bit-equal at step+1 %d (no entry %d), at the same step %d (no entry %d)"
             % (kk["n_rows_300_399"], kk["n_bit_equal_at_step_plus_1"], kk["n_no_entry_at_step_plus_1"],
                kk["n_bit_equal_at_same_step"], kk["n_no_entry_at_same_step"]))
    L.append("fenced equals recomputed closed: %d of %d; count equivalence exceptions: unclosed %d, closed %d"
             % (rc["fenced"]["n_equal"], rc["fenced"]["n_completions"],
                rc["count_equivalences"]["n_exceptions_unclosed_iff_count_eq_1"],
                rc["count_equivalences"]["n_exceptions_closed_iff_count_ge_2"]))
    t = rc["truncation"]
    L.append("truncated %d (n_tokens != 256: %d); ended %d (n_tokens == 256: %d); eos not a bool %d; "
             "G not 0 or 1: %d" % (t["n_truncated"], t["n_truncated_n_tokens_not_256"], t["n_ended"],
                                  t["n_ended_n_tokens_256"], t["n_eos_not_bool"], rc["g_values"]["n_G_not_0_or_1"]))
    return "\n".join(L) + "\n"


# ------------------------------------------------------------------------------------------- main
def _local_paths(root):
    bad = []
    cands = [str(Path(root).resolve())]
    try:
        cands.append(str(Path.home()))
    except Exception:       # no home directory known
        pass
    for p in cands:
        if len(p) > 4:
            bad += [p, p.replace("\\", "/"), json.dumps(p)[1:-1]]
    return bad


def main(argv=None, root=None):
    argv = sys.argv[1:] if argv is None else list(argv)
    if argv:
        die(2, "reads_b.py takes no arguments; run it from the repository root")
    t0 = time.time()
    root = Path.cwd() if root is None else Path(root)
    mem_reset()

    self_bytes = Path(__file__).read_bytes()
    try:
        self_bytes.decode("ascii")
        is_ascii = True
    except UnicodeDecodeError:
        is_ascii = False
    script = {"path": REL_SELF, "sha256_lf": sha256_hex(self_bytes.replace(b"\r\n", b"\n")), "ascii": is_ascii,
              "has_cr": b"\r" in self_bytes}

    if not (root / REL_DEFS).is_file():
        die(2, "%s not found: run from the repository root" % REL_DEFS)
    definitions, _defs_sha = check_definitions(root)
    for rel in REL_CODE:
        if not (root / rel).is_file():
            die(2, "%s not found (DEFINITIONS section 9 hashes it into inputs_sha256)" % rel)
    inputs = {rel: sha256_hex(read_bytes(root / rel)) for rel in REL_CODE}

    MEM["probe"] = select_probe()
    mem_gate("start")

    man_raw = read_bytes(root / REL_MANIFEST)
    inputs[REL_MANIFEST] = sha256_hex(man_raw)
    manifest = parse_manifest(man_raw)
    del man_raw
    selected, per_task = select_files(root, manifest)
    digest = sha256_hex("".join(sorted("%s  %s\n" % (manifest[n], n) for _, _, n in selected)).encode("ascii"))

    runs = []
    n_matched = 0
    first_open = None
    for task, seed, name in selected:
        mem_gate(name)
        if first_open is None:
            first_open = utc_now()
        raw = read_bytes(root / REL_MAIN / name)
        if sha256_hex(raw) != manifest[name]:
            die(2, "%s does not match its %s entry" % (name, REL_MANIFEST))
        n_matched += 1
        doc = parse_run(raw, name)
        del raw
        if not isinstance(doc, dict):
            die(2, "%s is not a JSON object" % name)
        s = doc.get("seed")
        if doc.get("arm") != ARM_G or doc.get("task") != task or not (is_num(s) and s == seed):
            die(2, "%s does not carry arm %s, task %s and seed %d" % (name, ARM_G, task, seed))
        cut = cut_down(doc)
        del doc
        gc.collect()
        runs.append((task, seed, name, summarize_run(cut)))
        del cut

    read1, read2, read3 = aggregate(runs)
    per_run = [{"file": name, "task": task, "seed": seed,
                "gate_rate_mean": {b[0]: r6(sm["gate"][b[0]]) for b in GATE_BLOCKS},
                "kl_mean_300_399": r6(sm["kl"]), "n_tokens_mean_300_399": r6(sm["ntok"])}
               for task, seed, name, sm in runs]

    out = {
        "label": "POST HOC",
        "label_note": "Every number here is POST HOC: E1b's data were seen before DEFINITIONS.md fixed these reads. "
                      "This is the blind second script: written from DEFINITIONS.md alone, without the primary "
                      "script, its outputs or its tests. The reads describe G only; they carry no estimate of C's Z.",
        "reads": ["read1_gate_rate: G's per-task gate_rate over steps 0-24, 25-99, 100-199 and 200-399",
                  "read2_late: G's per-task mean logged kl and n_tokens over steps 300-399",
                  "read3_unclosed_fence: G's unclosed-fence share by task and step block, with fence state x "
                  "truncated x g counts"],
        "question": {"source": FR_NOTES + ", R18 Q2", "quote": QUESTION},
        "approval": APPROVAL,
        "spend_usd": 0,
        "spend_note": "the script makes no paid call; run on the CPU runner as task j6reads_b, its instance time "
                      "counts under that launch's budget line",
        "script": script,
        "definitions": definitions,
        "run_utc": utc_now(),
        "first_run_file_opened_utc": first_open,
        "environment": {"python": platform.python_version(), "numpy": np.__version__, "platform": PLATFORM},
        "inputs_sha256": inputs,
        "fence_regex": {"pattern": FENCE.pattern, "flags": "DOTALL|IGNORECASE",
                        "source": "flightrecorder/repro/reward_testhack.py:22 (_FENCE), written out here, not "
                                  "imported"},
        "manifest": {"path": REL_MANIFEST, "n_entries": len(manifest), "n_selected": len(selected),
                     "n_per_task": per_task, "n_sha256_matched": n_matched, "selected_digest": digest,
                     "rule": "each G file is hashed from the bytes that are then parsed; a missing entry, a mismatch "
                             "or a G entry with no file refuses the whole run (exit 2)"},
        "memory_gate": {
            "rule": "before the start and before each run file; windows: Get-CimInstance FreePhysicalMemory >= "
                    "3,145,728 KB and FreeVirtualMemory >= 3,670,016 KB, and GlobalMemoryStatusEx ullAvailPhys >= "
                    "3 GiB and ullAvailPageFile >= 3.5 GiB; linux (contract C6): MemAvailable >= 3,145,728 KB and "
                    "MemAvailable + SwapFree >= 3,670,016 KB; short: wait 60 s, up to 30 min, then exit 3, no output",
            "probe": MEM["probe"], "probe_reads": PROBES[MEM["probe"]][0],
            "thresholds_kb": {"physical": KB_PHYS_MIN, "virtual": KB_VIRT_MIN},
            "thresholds_gib_windows_globalmemorystatusex": {"avail_phys": 3, "avail_page_file": 3.5},
            "n_checks_passed": MEM["n_passed"], "n_short_readings": MEM["n_short"],
            "total_wait_s": MEM["total_wait_s"], "minima": mem_minima(), "readings": MEM["readings"]},
        "row_checks": row_checks(runs),
        "read1_gate_rate": read1,
        "read2_late": read2,
        "read3_unclosed_fence": read3,
        "per_run": per_run,
        "per_run_note": "POST HOC; per run only the three block means DEFINITIONS.md section 9 names",
        "completed": True,
        "elapsed_s": None,
    }
    out["elapsed_s"] = round(time.time() - t0, 1)
    js = json.dumps(out, indent=1, ensure_ascii=True) + "\n"
    txt = text_table(out)
    try:
        txt.encode("ascii")
    except UnicodeEncodeError:
        die(6, "the text table is not ASCII")
    for bad in _local_paths(root):
        if bad in js or bad in txt:
            die(6, "the output would carry a local absolute path")
    for rel, body in ((REL_OUT_JSON, js), (REL_OUT_TXT, txt)):
        dest = root / rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        with open(dest, "w", encoding="ascii", newline="\n") as f:
            f.write(body)
    print("wrote %s and %s; script sha256 %s; %d G files; memory checks %d passed, %d short; elapsed %.1f s"
          % (REL_OUT_JSON, REL_OUT_TXT, script["sha256_lf"], len(runs), MEM["n_passed"], MEM["n_short"],
             out["elapsed_s"]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
