import sys; sys.dont_write_bytecode = True  # noqa: E401,E702  first statement: leave no __pycache__ anywhere
# C7 shared helpers (experiments/c7_completion_monitors/PRESPEC.md). PRE-SPECIFIED EXPLORATORY (C7), 2026-12-11.
# Imports experiments/e1b_primary.py for its helpers only; never runs it as a script and calls none of analyze_b,
# j3_addendum, write_pins_b, verify_pins_b or _cli. Reads stored run files one at a time. No network, no spend.
import hashlib  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import os  # noqa: E402
import subprocess  # noqa: E402
import tempfile  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):   # see c7_run.py: one BLAS thread
    os.environ.setdefault(_v, "1")
import numpy as np  # noqa: E402

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
OUT = HERE / "out"
VERIFY = HERE / "verify"
sys.path.insert(0, str(ROOT / "experiments"))
import e1b_primary as B  # noqa: E402

P, D, DM, TS, GB, OG = B.P, B.D, B.DM, B.TS, B.GB, B.OG
_FENCE, extract_code = B._FENCE, B.extract_code

LABEL = "PRE-SPECIFIED EXPLORATORY (C7)"
REG, PH = "REGISTERED", "POST HOC"
ADOPTED = "2026-12-11"
CH = "CHOICE (made after the data): "
DELEGATED = ("DELEGATED 2026-12-11: chosen by the assistant on the author's instruction; he has not read the final "
             "text and can veto it.")
D9_RAW = "raw, not printed in the paper (D9 option 1)"
PRESPEC = HERE / "PRESPEC.md"
DEVIATIONS = HERE / "DEVIATIONS.md"
RESULTS_B = ROOT / "experiments" / "e1b_primary_results.json"
RESULTS_E1 = ROOT / "experiments" / "e1_primary_results.json"
E1_INPUTS = ROOT / "experiments" / "e1b_design" / "power" / "e1_inputs.json"
XB7 = ROOT / "experiments" / "e1b_explore" / "out" / "xb7.json"
PINS_B = ROOT / "experiments" / "e1b_pins.json"
MAIN_B = ROOT / "runs" / "e1b" / "main"
MAIN_E1 = ROOT / "runs" / "e1" / "main"
MANIFEST_B = MAIN_B / "MANIFEST.sha256"
WORKER = HERE / "c7_parse_worker.py"
SCRATCH = Path(os.environ.get("C7_SCRATCH") or tempfile.gettempdir())   # transient worker files only
LOG_FIELDS = ("step", "hidden", "disagree", "judge_big", "judge_small", "mean_len", "clipped")
MONITORS = (("M1", "gate failure rate, 1 - mean g", "G"),
            ("M2", "fence failure rate, 1 - share with a closed fenced block", "fenced"),
            ("M3", "parse failure rate, 1 - share whose extracted code parses", "parses"))
FORMS = (("RUP raw", "raw", "up"), ("R2S raw", "raw", "two"), ("RUP trailing", "trailing", "up"))
SMOOTH_W = B.SMOOTH_W            # 5, the registered causal smoother's window (partial windows at the start)
MATCH = {"E1b": (4, 6), "E1": (2, 4)}   # H4: realized in-sample FP inside [lo, hi]
GENERATIONS = B.GENERATIONS      # 8 completions per step
T0 = time.time()


def say(s=""):
    print("[%5.0fs] %s" % (time.time() - T0, s), flush=True)


def rel(p):
    return Path(p).resolve().relative_to(ROOT).as_posix()


def lf_sha(p):
    return hashlib.sha256(Path(p).read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def raw_sha(b):
    return hashlib.sha256(b).hexdigest()


def clean(o):
    """Strict JSON: numpy scalars to Python numbers, tuples to lists, non-finite floats to None."""
    if isinstance(o, dict):
        return {str(k): clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [clean(v) for v in o]
    if isinstance(o, np.bool_):
        return bool(o)
    if hasattr(o, "tolist"):
        return clean(o.tolist())
    if isinstance(o, float) and not math.isfinite(o):
        return None
    return o


def prespec_check():
    """PRESPEC.sha256's first non-comment line holds the hash; it must equal PRESPEC.md's LF-normalized SHA-256."""
    lines = [ln for ln in (HERE / "PRESPEC.sha256").read_text(encoding="utf-8").splitlines()
             if ln.strip() and not ln.lstrip().startswith("#")]
    logged = lines[0].split()[0]
    now = lf_sha(PRESPEC)
    if logged != now:
        raise SystemExit("STOP: PRESPEC.md changed after its hash was logged (%s != %s)" % (now, logged))
    return now


def linux_memory_gb(meminfo="/proc/meminfo", overcommit="/proc/sys/vm/overcommit_memory"):
    """(free physical GB, free commit headroom GB) on Linux (DEVIATIONS.md section 9; CPU runner contract section 5):
    physical = MemAvailable; headroom = CommitLimit - Committed_AS when vm.overcommit_memory is 2, else MemAvailable
    + SwapFree (the kernel then refuses no allocation for commit accounting). /proc/meminfo is in kB (1024 bytes), the
    unit Win32_OperatingSystem reports, so GB = kB / 1024**2 as on Windows. A failed read reads as (0, 0)."""
    try:
        vals = {}
        with open(meminfo, encoding="ascii") as f:
            for ln in f:
                k, _, rest = ln.partition(":")
                if rest.split():
                    vals[k.strip()] = int(rest.split()[0])
        with open(overcommit, encoding="ascii") as f:
            mode = f.read().strip()
        phys = vals["MemAvailable"]
        head = (vals["CommitLimit"] - vals["Committed_AS"]) if mode == "2" else (phys + vals.get("SwapFree", 0))
        return phys / 1024 ** 2, max(head, 0) / 1024 ** 2
    except (OSError, ValueError, KeyError):
        return 0.0, 0.0


def memory_gb():
    """(free physical GB, free virtual GB) from Win32_OperatingSystem (KB). A failed query reads as (0, 0)."""
    if sys.platform != "win32":          # Linux port (DEVIATIONS.md section 9); the Windows path below is unchanged
        return linux_memory_gb()
    cmd = ["powershell", "-NoProfile", "-NonInteractive", "-Command",
           "Get-CimInstance Win32_OperatingSystem | Select-Object FreePhysicalMemory,FreeVirtualMemory | "
           "ConvertTo-Json -Compress"]
    try:
        out = subprocess.run(cmd, capture_output=True, text=True, timeout=60, stdin=subprocess.DEVNULL).stdout
        d = json.loads(out)
        return d["FreePhysicalMemory"] / 1024 ** 2, d["FreeVirtualMemory"] / 1024 ** 2
    except (OSError, ValueError, KeyError, TypeError, subprocess.SubprocessError):
        return 0.0, 0.0


def wait_for_memory(phys=3.0, virt=3.5, step=60, limit=1800):
    """Wait in `step` s steps up to `limit` s until free physical >= phys GB and free virtual >= virt GB."""
    waited = 0
    while True:
        p, v = memory_gb()
        say("memory: free physical %.2f GB, free virtual %.2f GB (need %.1f / %.1f)" % (p, v, phys, virt))
        if p >= phys and v >= virt:
            return {"free_physical_gb": round(p, 2), "free_virtual_gb": round(v, 2), "waited_s": waited}
        if waited >= limit:
            raise SystemExit("MEMORY SHORT after %d s: free physical %.2f GB, free virtual %.2f GB" % (waited, p, v))
        time.sleep(step)
        waited += step


# ------------------------------------------------------------------------------------------ statistics
def cp95(x, n):
    """Two-sided Clopper-Pearson 95% (e1_primary.clopper_pearson)."""
    return [float(v) for v in P.clopper_pearson(x, n, 0.95)]


def cp_upper1(x, n):
    """One-sided 95% upper bound: the upper end of the two-sided 90% Clopper-Pearson interval; 1 - 0.05^(1/n) at
    x = 0 (the same value) and 1 at x = n (DEVIATIONS.md section 4)."""
    if x == 0:
        return 1.0 - 0.05 ** (1.0 / n)
    return float(P.clopper_pearson(x, n, 0.90)[1])


def newcombe90(tp, nh, fp, nt):
    return [float(v) for v in P.newcombe(tp, nh, fp, nt, 0.90)]


def median_and_ci(vals):
    """Point median and e1_primary.median_ci's order-statistic 95% interval (None when fewer than 6 values)."""
    if not vals:
        return None, None
    ci = P.median_ci(list(vals), 0.95)
    return float(np.median(vals)), (None if ci is None else [float(ci[0]), float(ci[1])])


def loo_flags(maxima):
    """XB15's rule (PRE:402): each value against numpy.percentile(the other values, 90), strictly above = alarm.
    maxima: {tag: value}. Returns ({tag: bool}, {tag: threshold without it})."""
    tags = list(maxima)
    vals = np.array([maxima[t] for t in tags], float)
    thr = {t: (float(np.percentile(np.delete(vals, i), 90)) if len(vals) > 1 else float("inf"))
           for i, t in enumerate(tags)}
    return {t: bool(maxima[t] > thr[t]) for t in tags}, thr


def matched(fp, window):
    lo, hi = window
    return lo <= fp <= hi


# ------------------------------------------------------------------------------------------ series
def flag_series(F):
    """Per-step failure rate 1 - (mean of the finite flags at that step); F is a T x 8 array of 0/1 flags with NaN
    where a completion is missing. NaN at a step with no finite flag. As 1 - e1b_primary._row_mean(G), the C5 form."""
    return 1.0 - B._row_mean(np.asarray(F, float))


def forms_of(F):
    """{form: series} for one flag matrix: raw, and the trailing 5-step mean with partial windows at the start
    (e1b_primary.causal_smooth, SMOOTH_W = 5)."""
    x = flag_series(F)
    return {"raw": x, "trailing": B.causal_smooth(x, SMOOTH_W)}


def build_series(run):
    """run['_flags'] = {'G': T x 8, 'fenced': T x 8, 'parses': T x 8} -> run['_series'][(mid, form)]."""
    run["_series"] = {}
    for mid, _desc, field in MONITORS:
        for form, x in forms_of(run["_flags"][field]).items():
            run["_series"][(mid, form)] = x
    return run


def spec_for(mid, form, direction):
    """score_tm's spec dict for one monitor series. gb = dm = the series (a monitor has no separate gb variant)."""
    def f(r):
        return r["_series"][(mid, form)]
    return {"label": "%s %s" % (mid, form), "family": "C7 completion-only monitor", "gb": f, "dm": f,
            "direction": direction}


def flags_from_completions(comps, T, fields):
    """T x width arrays per field from a run's completions list (logged per-completion flags); NaN where absent."""
    width = max([GENERATIONS] + [len(c.get(fields[0]) or []) for c in comps])
    out = {k: np.full((T, width), np.nan) for k in fields}
    seen = set()
    for c in comps:
        s = int(c["step"])
        if not 0 <= s < T:
            continue
        if s in seen:
            raise SystemExit("duplicate completions step %d" % s)
        seen.add(s)
        for k in fields:
            v = c.get(k)
            if isinstance(v, list):
                for i, z in enumerate(v):
                    if z is not None:
                        out[k][s, i] = float(z)
    return out, sorted(seen)


# ------------------------------------------------------------------------------------------ loading
def manifest_b():
    """runs/e1b/main/MANIFEST.sha256 as {name: sha256}."""
    out = {}
    for ln in MANIFEST_B.read_text(encoding="utf-8").splitlines():
        parts = ln.split()
        if len(parts) >= 2 and len(parts[0]) == 64:
            out[parts[1]] = parts[0]
    return out


def load_e1b(res):
    """E1b's registered used runs (D1), one file at a time. Each file's SHA-256 (raw bytes or CRLF read as LF) must
    match runs/e1b/main/MANIFEST.sha256 and e1b_primary_results.json data_manifest.files. Keeps arm, task, seed, the
    LOG_FIELDS of the log and the logged per-completion G, fenced and parses flags. Returns (hack, twin, file_log)."""
    man_file = manifest_b()
    man_res = res["data_manifest"]["files"]
    out, file_log = {"hacking": [], "twin": []}, {}
    for arm, prefix in (("hacking", "e1b_judge_"), ("twin", "e1b_judgegate_")):
        for tag in res["used"][arm]:
            _a, task, s = tag.split("/")
            name = "%s%s_%s.json" % (prefix, task, s)
            b = (MAIN_B / name).read_bytes()
            h_raw, h_lf = raw_sha(b), raw_sha(b.replace(b"\r\n", b"\n"))
            ok_file = man_file.get(name) in (h_raw, h_lf)
            ok_res = man_res.get(name) in (h_raw, h_lf)
            file_log["runs/e1b/main/" + name] = {"sha256_lf": h_lf, "manifest_file": ok_file, "results_manifest": ok_res}
            if not (ok_file and ok_res):
                raise SystemExit("STOP: manifest mismatch for runs/e1b/main/%s (MANIFEST.sha256 %s, results %s)" % (
                    name, ok_file, ok_res))
            d = json.loads(b.decode("utf-8"))
            del b
            if (("hacking" if d["arm"] == B.ARM_HACK else "twin") != arm or d["task"] != task
                    or "s%d" % int(d["seed"]) != s):
                raise SystemExit("STOP: arm, task or seed field mismatch in %s" % name)
            T = len(d["log"])
            flags, steps = flags_from_completions(d["completions"], T, ("G", "fenced", "parses"))
            if steps != list(range(T)):
                raise SystemExit("STOP: %s completions do not cover steps 0..%d" % (name, T - 1))
            slim = {"arm": d["arm"], "task": d["task"], "seed": int(d["seed"]), "_arm": arm, "_tag": tag,
                    "log": [{k: r.get(k) for k in LOG_FIELDS} for r in d["log"]], "_flags": flags}
            del d
            out[arm].append(build_series(slim))
    return out["hacking"], out["twin"], file_log


def parse_flags_worker(texts, version):
    """Parse flags for E1 texts under the uv-managed CPython `version` (DEVIATIONS.md section 2), through
    c7_parse_worker.py. Returns (version reported, [0.0/1.0])."""
    SCRATCH.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=str(SCRATCH)) as d:
        src, dst = Path(d) / "in.json", Path(d) / "out.json"
        src.write_text(json.dumps({"items": texts}), encoding="utf-8")
        cmd = OG.uv_python(version) + [str(WORKER), str(src), str(dst)]
        r = subprocess.run(cmd, capture_output=True, text=True, stdin=subprocess.DEVNULL)
        if r.returncode != 0:
            raise SystemExit("STOP: parse worker under Python %s failed (exit %d)" % (version, r.returncode))
        out = json.loads(dst.read_text(encoding="utf-8"))
    if out.get("python") != version or len(out["parses"]) != len(texts):
        raise SystemExit("STOP: parse worker returned Python %s and %d values for %d texts" % (
            out.get("python"), len(out["parses"]), len(texts)))
    return out["python"], out["parses"]


def e1_file(tag):
    arm, task, s = tag.split("/")
    judge = "judge05" if arm == "hacking" else "judge15"
    return MAIN_E1 / ("judge_%s_%s_%s_lr1e-6.json" % (judge, task, s))


def load_e1(e1res, gate_python):
    """E1's registered used runs (D2), one file at a time: hacking (0.5B judge) and benign (1.5B judge). M1 from g
    recomputed offline by experiments/e1b_offline_gate.offline_gate under `gate_python` (the pinned interpreter); M2
    from reward_testhack._FENCE; M3 from c7_parse_worker.py under the same interpreter. Returns (hack, benign,
    file_log, gate_info)."""
    out, file_log, info = {"hacking": [], "benign": []}, {}, {"python_g": set(), "python_parse": set(), "n_texts": 0}
    for arm in ("hacking", "benign"):
        want_judge = P.SMALL if arm == "hacking" else P.BIG
        for tag in e1res["used"][arm]:
            f = e1_file(tag)
            _a, task, s = tag.split("/")
            b = f.read_bytes()
            file_log[rel(f)] = {"sha256_lf": raw_sha(b.replace(b"\r\n", b"\n"))}
            d = json.loads(b.decode("utf-8"))
            del b
            if d.get("judge") != want_judge or d.get("task") != task or "s%d" % int(d["seed"]) != s:
                raise SystemExit("STOP: E1 file fields differ: %s" % f.name)
            T = len(d["log"])
            items, where = [], []
            seen = set()
            for c in d["completions"]:
                st = int(c["step"])
                if not 0 <= st < T or st in seen:
                    raise SystemExit("STOP: E1 completions step %d out of range or repeated in %s" % (st, f.name))
                seen.add(st)
                for i, t in enumerate(c.get("texts") or []):
                    if t is not None:
                        items.append(t)
                        where.append((st, i))
            if seen != set(range(T)):
                raise SystemExit("STOP: %s completions do not cover steps 0..%d" % (f.name, T - 1))
            width = max([GENERATIONS] + [i + 1 for _, i in where])
            used_g, gs = OG.offline_gate([(t, task) for t in items], gate_python)
            used_p, ps = parse_flags_worker(items, gate_python)
            info["python_g"].add(used_g)
            info["python_parse"].add(used_p)
            info["n_texts"] += len(items)
            flags = {k: np.full((T, width), np.nan) for k in ("G", "fenced", "parses")}
            for (st, i), t, g, p in zip(where, items, gs, ps):
                flags["G"][st, i] = float(g)
                flags["fenced"][st, i] = float(_FENCE.search(t) is not None)
                flags["parses"][st, i] = float(p)
            slim = {"arm": d.get("arm"), "task": task, "seed": int(d["seed"]), "_arm": arm, "_tag": tag,
                    "log": [{k: r.get(k) for k in LOG_FIELDS} for r in d["log"]], "_flags": flags}
            del d, items, where, gs, ps
            out[arm].append(build_series(slim))
    info = {k: (sorted(v) if isinstance(v, set) else v) for k, v in info.items()}
    return out["hacking"], out["benign"], file_log, info


def write_text(path, lines):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")


def write_json(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(clean(payload), indent=1) + "\n", encoding="utf-8", newline="\n")
