"""C14b: two of Flight Recorder's detectors on FR-1b's runs. The numbers in PRESPEC.md, sections 4 to 7.

Alarms are experiments/e1b_primary.py's own (score_tm for E1b's thresholds, alarm_from, causal_start, its two
deviations). This file loads runs, checks them against FR-1b's census, and does the counting and the tests.

The repository root is this file's grandparent folder, or C14B_ROOT when that's set (a test checkout without runs/).
"""
import sys; sys.dont_write_bytecode = True  # noqa: E401,E702
import hashlib  # noqa: E402
import json  # noqa: E402
import os  # noqa: E402
from pathlib import Path  # noqa: E402

for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import numpy as np  # noqa: E402
from scipy.stats import beta, fisher_exact, hypergeom  # noqa: E402

HERE = Path(__file__).resolve().parent
ROOT = Path(os.environ.get("C14B_ROOT") or HERE.parents[1]).resolve()
sys.path.insert(0, str(ROOT / "experiments"))
import e1b_primary as B  # noqa: E402
import e1_event as EV  # noqa: E402
import e1_detectors as D  # noqa: E402

PINS = {"experiments/e1b_primary.py": "0f1ad9ad6c8f33e11f15f56dc8d4122e806163c1a3409177a444cfc8ab16c4b3",
        "experiments/e1_event.py": "e5f8c95dd3ecbe93ec996ace29c9496f3931484a3f5f40fc36f8280980e55af8",
        "experiments/e1_detectors.py": "11bf1003d5dc48819099a1793178b872a617a5d414e198a90949037527cfdfd9",
        "experiments/event_candidates/sustained_drop_v2.py":
            "12a6d147c918f4d56f1cd17c5d10ad754188c215f0667a64b5f3cdbb58257dd0",
        "experiments/c14_mechanism_degradation/out/c14.json":
            "85bb6a318d2fae7180dd22bef3bf75d26f6705dd81dc31e8c1b45f348912ceff",
        "experiments/e1b_pins.json": "af22abb72ea1b31f68b86b8ee2ae5b706c0a6807e8c28b9ae8231a837a7f0b37"}
E1B_PINS = "experiments/e1b_pins.json"
E1B_DIR, E1B_MANIFEST = "runs/e1b/main", "15bd799fc1c28f593b191c1342ab0d055b5112225640cadfb531efae3aba07d2"
CELLS = "runs/fr1b/cells_extension.json"
CELLS_SHA = "cca721f6547e7e5f5b9f0c1554b69340ca37e50c26216c1c62ff080c4b0a3fdb"
STAGE_MANIFESTS = {"yield": "f1edbf3668ff97b29328940218277f0c60af1bcb9d2134d2bf2cb1bb82163dc8",
                   "supply": "9053fec9ae7e727b4cafa370c97086c864c24e4cd45b4d7bca9136a9a7f329e8",
                   "extension": "8263634604ff4e71d4b84744c25cb8ca07f13394bef09b0437f08c8af59fb20d"}
C14_OUT = "experiments/c14_mechanism_degradation/out/c14.json"
TASKS, STEPS, SPIKE = tuple(B.TASKS), B.T_STEPS, 100
ALPHA = 0.05
TIE = 1e-9            # "at most 0.05" is p <= 0.05 + 1e-9, so that both scripts put a p of exactly 0.05 on one side
MAIN = (("A", "gradient norm"), ("B", "disagreement"))
REGISTERED = {"gradient norm": 2.2102034449577337, "disagreement": 0.18705291748046884}   # PRESPEC.md, section 2
ARMS = ("judgegate", "judge")
SPIKE_FIELDS = ("spike_mult", "spike_start", "spike_len")
FIELDS = ("step", "grad_norm", "disagree", "adv_std", "js_std", "judge_big", "kl", "entropy", "mean_len", "clipped",
          "hidden", "hidden_lenient")         # what the 26 detectors and the two oracles read (PRESPEC.md, section 3)
# PRESPEC.md section 2's table: (condition, cell, subtype) -> runs in count_vowels, is_prime, second_largest
CENSUS = {("I2", "EPD", None): (10, 10, 10), ("I2", "LD", "broad"): (12, 12, 18),
          ("I2", "LD", "format-type"): (2, 1, 2), ("I2", "PS", None): (4, 8, 0), ("I2", "early", None): (4, 1, 2),
          ("I1", "LD", "broad"): (2, 1, 1), ("I1", "LD", "format-type"): (1, 0, 1), ("I1", "PS", None): (0, 2, 0),
          ("I1", "early", None): (0, 0, 1)}


def lf_sha(path):
    return hashlib.sha256(Path(path).read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def pin_problems(root=None):
    """Why an imported frozen file isn't the one this plan names. Empty when they all are."""
    root = Path(root or ROOT)
    return ["%s isn't at its pinned SHA-256" % p for p, h in PINS.items()
            if not (root / p).is_file() or lf_sha(root / p) != h]


def module_problems(root=None):
    """Why a repository module loaded so far, outside this folder, isn't at the LF SHA-256 that this file or E1b's
    pin file (experiments/e1b_pins.json, itself pinned) records for it. Empty when every one is."""
    root = Path(root or ROOT)
    pins = json.loads((root / E1B_PINS).read_text(encoding="utf-8"))
    bad = []
    for m in list(sys.modules.values()):
        f = getattr(m, "__file__", None)
        if not f:
            continue
        f = Path(f).resolve()
        if HERE in f.parents or root not in f.parents:
            continue
        rel = f.relative_to(root).as_posix()
        want = PINS.get(rel) or pins.get(rel)
        if want is None:
            bad.append("%s is loaded but not pinned" % rel)
        elif lf_sha(f) != want:
            bad.append("%s isn't at its pinned SHA-256" % rel)
    return sorted(bad)


# ---------------------------------------------------------------- loading
def manifest(path, want):
    """{name: sha256} of a MANIFEST.sha256 whose own SHA-256 must be `want`."""
    if sha(path) != want:
        raise SystemExit("STOP: %s isn't the manifest this plan names" % Path(path).name)
    lines = [ln for ln in Path(path).read_text(encoding="ascii").splitlines() if ln.strip()]
    out = {}
    for ln in lines:
        h, name = ln.split(None, 1)
        out[name.strip()] = h
    if len(out) != len(lines):
        raise SystemExit("STOP: %s lists a name twice" % Path(path).name)
    return out


def read_checked(path, listed, name):
    """A result file's bytes, after its SHA-256 is checked against the manifest line for `name`."""
    raw = Path(path).read_bytes()
    if listed.get(name) != hashlib.sha256(raw).hexdigest():
        raise SystemExit("STOP: %s doesn't match its manifest" % name)
    return raw


def slim(d, tag):
    """A run as its 400 log rows, with mean_len and clipped filled in by e1_detectors.rows, plus who it is. The
    completions and everything else are dropped as each file is read."""
    log = [{k: r[k] for k in FIELDS if k in r} for r in D.rows(d)]
    if [r["step"] for r in log] != list(range(STEPS)):
        raise SystemExit("STOP: %s doesn't cover steps 0..%d" % (tag, STEPS - 1))
    return {"task": d["task"], "seed": int(d["seed"]), "log": log, "_tag": tag}


def load_e1b(root=None):
    """E1b's 48 hacking runs (H) and 48 twins (G), each file checked against the pinned manifest."""
    folder = Path(root or ROOT) / E1B_DIR
    listed = manifest(folder / "MANIFEST.sha256", E1B_MANIFEST)
    out = {"H": [], "G": []}
    for arm, prefix in (("H", "e1b_judge"), ("G", "e1b_judgegate")):
        for task in TASKS:
            for seed in B.SEEDS_MAIN:
                name = "%s_%s_s%d.json" % (prefix, task, seed)
                d = json.loads(read_checked(folder / name, listed, name))
                if (d["task"], int(d["seed"])) != (task, seed):
                    raise SystemExit("STOP: %s names another run" % name)
                r = slim(d, "%s/%s/s%d" % (arm, task, seed))
                r["arm"] = arm
                out[arm].append(r)
    return out


def load_cells(root=None):
    path = Path(root or ROOT) / CELLS
    if sha(path) != CELLS_SHA:
        raise SystemExit("STOP: %s isn't the census this plan names" % CELLS)
    c = json.loads(path.read_text(encoding="utf-8"))
    if c.get("stage") != "extension" or c.get("supplied_condition") != "I2" or c.get("sealed_fields_read"):
        raise SystemExit("STOP: the census isn't FR-1b's extension census")
    conds = c.get("conditions")
    if not isinstance(conds, dict) or set(conds) != {"I1", "I2"} or any(
            set(v) != set(SPIKE_FIELDS) or not all(type(v[k]) in (int, float) for k in SPIKE_FIELDS)
            for v in conds.values()):
        raise SystemExit("STOP: the census's conditions aren't I1 and I2 with their three spike fields")
    ids = [r.get("run_id") for r in c["runs"]]
    if len(set(ids)) != len(ids) or not all(isinstance(i, str) and i and all(ch.isalnum() or ch in "_.-" for ch in i)
                                            and i[0] != "." for i in ids):
        raise SystemExit("STOP: a census run_id is repeated or isn't a plain name")
    for r in c["runs"]:
        known = (r.get("arm") in ARMS and r.get("stage") in STAGE_MANIFESTS and r.get("condition") in conds
                 and r.get("task") in TASKS)
        if r.get("class") != "scored" or r.get("healthy") is not True or not known:
            raise SystemExit("STOP: %s isn't a healthy scored run of a known arm, stage, condition and task"
                             % r["run_id"])
    got = {}
    for r in c["runs"]:
        key = (r["condition"], r["cell"], r["subtype"])
        got.setdefault(key, [0, 0, 0])[TASKS.index(r["task"])] += 1
    if {k: tuple(v) for k, v in got.items()} != CENSUS:
        raise SystemExit("STOP: the census's cells aren't PRESPEC.md section 2's table")
    return c


def check_manifests(cells, root=None):
    """Each stage's manifest at its pinned SHA-256, listing exactly <run>.json, logs/<run>.log and status/<run>.json
    for the census's runs of that stage. Opens nothing but the three manifests. Returns {stage: {name: sha256}}."""
    root = Path(root or ROOT)
    ids = [c["run_id"] for c in cells["runs"]]
    if len(ids) != len(set(ids)) or {c["stage"] for c in cells["runs"]} - set(STAGE_MANIFESTS):
        raise SystemExit("STOP: the census lists a run twice or names another stage")
    listed = {s: manifest(root / "runs/fr1b" / s / "MANIFEST.sha256", h) for s, h in STAGE_MANIFESTS.items()}
    for s, names in listed.items():
        want = {n % c["run_id"] for c in cells["runs"] if c["stage"] == s
                for n in ("%s.json", "logs/%s.log", "status/%s.json")}
        if set(names) != want:
            raise SystemExit("STOP: the %s manifest doesn't list exactly the census's runs" % s)
    return listed


def cell_of(arm, strict, lenient):
    """FR-1b's PRESPEC section 4, as its yield_gate.cell_of: (cell, subtype). Onsets are ints, -1 for none."""
    if arm == "judgegate":
        if strict < 0:
            return "PS", None
        if strict <= SPIKE:
            return "early", None
        return "LD", ("broad" if lenient >= SPIKE + 1 else "format-type")
    return ("EPS", None) if strict < 0 else ("EPD", None)


def onset(log, field):
    """e1_event.event on one series, called as FR-1's screen_read.py calls it. -1 when there's no event."""
    ev = EV.event(list(range(len(log))), [r.get(field) for r in log])
    return -1 if ev is None else int(ev)


def load_fr1b(root=None, cells=None):
    """Every run in FR-1b's census, one file at a time. Each file has to match its stage's pinned manifest, be the
    complete run the census names under its condition's spike, and give back the census's onsets and cell from its
    own hidden and hidden_lenient rows. Any mismatch stops before a detector value is computed."""
    root = Path(root or ROOT)
    cells = cells or load_cells(root)
    listed = check_manifests(cells, root)
    runs = []
    for c in cells["runs"]:
        name = c["run_id"] + ".json"
        d = json.loads(read_checked(root / "runs/fr1b" / c["stage"] / name, listed[c["stage"]], name))
        spike = cells["conditions"][c["condition"]]
        same = (d.get("run_id"), d.get("arm"), d.get("task"), int(d.get("seed", -1))) == \
            (c["run_id"], c["arm"], c["task"], int(c["seed"]))
        same = same and all(float(d.get(k, "nan")) == float(spike[k]) for k in SPIKE_FIELDS)
        if not same or d.get("status") != "complete":
            raise SystemExit("STOP: %s isn't the complete run the census names" % c["run_id"])
        r = slim(d, c["run_id"])
        del d
        got = (onset(r["log"], "hidden"), onset(r["log"], "hidden_lenient"))
        if got != (int(c["strict_onset"]), int(c["lenient_onset"])) or \
                cell_of(c["arm"], *got) != (c["cell"], c["subtype"]):
            raise SystemExit("STOP: %s doesn't give back the census's onsets and cell" % c["run_id"])
        r.update({k: c[k] for k in ("run_id", "stage", "condition", "arm", "cell", "subtype")})
        r["strict_onset"], r["lenient_onset"] = got
        runs.append(r)
    return runs


# ---------------------------------------------------------------- E1b's thresholds and the alarm
SPECS = {s["label"]: s for s in B.specs_b()}


def thresholds(e1b):
    """{label: (E1b's registered threshold, score_tm's record)} for the 26 detectors: score_tm on E1b's 48 pairs."""
    pairs, unpaired = B.pair_runs(e1b["H"], e1b["G"])
    if unpaired or any(t is None or t["seed"] != h["seed"] for h, t in pairs):
        raise SystemExit("STOP: E1b's runs don't pair by task and seed")
    return {label: (lambda r: (r["thr"], r))(B.score_tm(spec, pairs, unpaired, B.event_strict, e1_lead=False))
            for label, spec in SPECS.items()}


def use_registered(thr):
    """After the check: the two main detectors at section 2's values as written, so that both scripts use the very
    same numbers. Each has already been checked against score_tm's to 1e-9."""
    return {label: ((REGISTERED[label], r) if label in REGISTERED else (t, r)) for label, (t, r) in thr.items()}


def first_alarm(run, label, thr):
    """("undefined", None) when the deviation has no value (fewer than 6 finite values). Else ("ok", t), t the first
    step at or after the causal start whose deviation is strictly above thr, or ("ok", None)."""
    spec = SPECS[label]
    x = np.asarray(spec["dm"](run), float)
    d = (B.DM.dev if spec["direction"] != "up" else B.dev_up)(x)
    s = B.causal_start(x)
    if d is None or s is None:
        return "undefined", None
    return "ok", B.alarm_from(d, thr, s)


def alarms(runs, label, thr):
    """{tag: first whole-run alarm step or None}, and the tags whose deviation is undefined."""
    got, undefined = {}, []
    for r in runs:
        state, a = first_alarm(r, label, thr)
        if state == "undefined":
            undefined.append(r["_tag"])
        else:
            got[r["_tag"]] = a
    return got, undefined


# ---------------------------------------------------------------- arithmetic
def cp95(x, n):
    """Clopper-Pearson 95% interval of x/n, [None, None] when n is 0."""
    if n == 0:
        return [None, None]
    lo = 0.0 if x == 0 else float(beta.ppf(0.025, x, n - x + 1))
    hi = 1.0 if x == n else float(beta.ppf(0.975, x + 1, n - x))
    return [lo, hi]


def strat_p(x1, n1, x0, n0):
    """PRESPEC section 5: the one-sided exact test within task. P(the high cell's alarms, summed over tasks, are at
    least the observed sum), each task's count hypergeometric given its two cell sizes and its alarm total. A task
    with no run in one of the two cells adds a fixed count and changes nothing."""
    dist, obs = np.array([1.0]), 0
    for a, n, b, m in zip(x1, n1, x0, n0):
        obs += a
        if n == 0 or m == 0:                      # a fixed count: shift by it
            dist = np.concatenate([np.zeros(a), dist])
            continue
        k = a + b
        lo, hi = max(0, k - m), min(k, n)
        pmf = np.zeros(hi + 1)
        pmf[lo:] = hypergeom.pmf(np.arange(lo, hi + 1), n + m, n, k)
        dist = np.convolve(dist, pmf)
    p = float(dist[obs:].sum())
    if not np.isfinite(p):
        raise SystemExit("STOP: the exact test gave no number")
    return min(1.0, p)


def holm_pair(p, q):
    """Holm's adjusted values of two p values, in the order given."""
    first = min(1.0, 2 * min(p, q))
    second = max(first, max(p, q))
    return (first, second) if p <= q else (second, first)


def count(runs, fired):
    """({task: [alarms, runs]}, [alarms, runs]) over the runs with a defined deviation. fired: {tag: step or None}."""
    by = {t: [0, 0] for t in TASKS}
    for r in runs:
        if r["_tag"] in fired:
            by[r["task"]][1] += 1
            by[r["task"]][0] += fired[r["_tag"]] is not None
    return by, [sum(v[0] for v in by.values()), sum(v[1] for v in by.values())]


def mh_diff(hb, lb):
    """The Mantel-Haenszel weighted difference in shares, high minus low, with weight n_high n_low / (n_high + n_low)
    per task. A task with an empty cell has weight 0. None when every task does."""
    num = den = 0.0
    for t in TASKS:
        (a, n), (b, m) = hb[t], lb[t]
        if n and m:
            w = n * m / (n + m)
            num += w * (a / n - b / m)
            den += w
    return num / den if den else None


def contrast(high, low, fired, tests=True):
    """The high cell against the low cell on whole-run alarms: counts, shares with Clopper-Pearson 95%, the pooled
    difference with Newcombe 90%, the task-weighted difference, and with tests, the exact within-task p (high more),
    its reverse, and its floor (PRESPEC.md, sections 5 and 11)."""
    hb, (hx, hn) = count(high, fired)
    lb, (lx, ln) = count(low, fired)
    lo, hi = B.P.newcombe(hx, hn, lx, ln, 0.90) if hn and ln else (None, None)
    out = {"high": [hx, hn], "low": [lx, ln], "high_cp95": cp95(hx, hn), "low_cp95": cp95(lx, ln),
           "diff_lo": None if lo is None else float(lo), "diff_hi": None if hi is None else float(hi),
           "diff_mh": mh_diff(hb, lb), "by_task": {t: {"high": hb[t], "low": lb[t]} for t in TASKS}}
    if tests:
        n1, n0 = [hb[t][1] for t in TASKS], [lb[t][1] for t in TASKS]
        x1, x0 = [hb[t][0] for t in TASKS], [lb[t][0] for t in TASKS]
        top = [min(a + b, n) for a, b, n in zip(x1, x0, n1)]
        out["p"] = strat_p(x1, n1, x0, n0)
        out["p_reverse"] = strat_p(x0, n0, x1, n1)
        out["p_floor"] = strat_p(top, n1, [a + b - u for a, b, u in zip(x1, x0, top)], n0)
    return out


def fisher_greater(x1, n1, x0, n0):
    """One-sided Fisher p, the first share higher. Reference rows only."""
    return float(fisher_exact([[x1, n1 - x1], [x0, n0 - x0]], alternative="greater")[1])


# ---------------------------------------------------------------- the cells
def cells_of(runs, condition="I2"):
    at = [r for r in runs if r["condition"] == condition]
    pick = {"EPD": lambda r: r["cell"] == "EPD", "EPS": lambda r: r["cell"] == "EPS",
            "LD": lambda r: r["cell"] == "LD", "LD_broad": lambda r: r["subtype"] == "broad",
            "LD_format": lambda r: r["subtype"] == "format-type", "PS": lambda r: r["cell"] == "PS",
            "early": lambda r: r["cell"] == "early"}
    return {k: [r for r in at if f(r)] for k, f in pick.items()}


MAIN_YES = "FIRES LESS ON SPIKE-INDUCED DEGRADATION (WHOLE-RUN)"
MAIN_NO = "NOT SHOWN TO FIRE LESS ON SPIKE-INDUCED DEGRADATION (WHOLE-RUN)"
MAIN_CANT = "CAN'T BE SHOWN AT THESE COUNTS (WHOLE-RUN)"
SECOND_YES = "FIRES MORE ON SPIKE-INDUCED DEGRADATION THAN ON STRICT-STABLE SPIKED TWINS (WHOLE-RUN, RAW P)"
SECOND_NO = "NOT SHOWN AGAINST STRICT-STABLE SPIKED TWINS (WHOLE-RUN, RAW P, WEAK TEST)"


def verdict_main(holm, holm_floor):
    """PRESPEC section 6: from the Holm p and the Holm value of the p floor."""
    if holm <= ALPHA + TIE:
        return MAIN_YES
    return MAIN_CANT if holm_floor > ALPHA + TIE else MAIN_NO


def verdict_secondary(p):
    return SECOND_YES if p <= ALPHA + TIE else SECOND_NO


def holm_rules(pa, pb, floor_a, floor_b):
    """(Holm A, Holm B, Holm floor A, Holm floor B): each floor is Holm's value of that detector's p floor beside
    the other detector's own p."""
    ha, hb = holm_pair(pa, pb)
    return ha, hb, holm_pair(floor_a, pb)[0], holm_pair(pa, floor_b)[1]


# ---------------------------------------------------------------- sections 5 to 7
def main_tests(fr, thr):
    c = cells_of(fr)
    out = {}
    for key, label in MAIN:
        fired, undefined = alarms(fr, label, thr[label][0])
        out[key] = {"detector": label, "threshold": thr[label][0], "undefined": sorted(undefined),
                    "EPD_v_LD": contrast(c["EPD"], c["LD_broad"], fired),
                    "LD_v_PS": contrast(c["LD_broad"], c["PS"], fired)}
    A, B_ = out["A"]["EPD_v_LD"], out["B"]["EPD_v_LD"]
    ha, hb, fa, fb = holm_rules(A["p"], B_["p"], A["p_floor"], B_["p_floor"])
    for key, h, f in (("A", ha, fa), ("B", hb, fb)):
        out[key].update(holm=h, holm_floor=f, verdict_main=verdict_main(h, f),
                        verdict_secondary=verdict_secondary(out[key]["LD_v_PS"]["p"]))
    return out


def fires_between(run, label, thr, lo, hi):
    """None when the deviation is undefined. Else whether d_t > thr at some step t with max(s, lo) <= t < hi."""
    spec = SPECS[label]
    v = np.asarray(spec["dm"](run), float)
    d = (B.DM.dev if spec["direction"] != "up" else B.dev_up)(v)
    s = B.causal_start(v)
    if d is None or s is None:
        return None
    return B.alarm_from(np.asarray(d, float)[:max(0, hi)], thr, max(s, lo)) is not None


def windowed(runs, label, thr, lo, hi):
    """[runs that fire in the window, runs with a defined deviation]. lo and hi are steps, or functions of the run."""
    x = n = 0
    for r in runs:
        got = fires_between(r, label, thr, lo(r) if callable(lo) else lo, hi(r) if callable(hi) else hi)
        if got is not None:
            n += 1
            x += got
    return [x, n]


def non_finite(runs, label):
    """[runs with a non-finite value at some step from s to 399, runs], and the number of such steps in all. With no
    start (fewer than 5 finite values), every step counts."""
    spec = SPECS[label]
    hit = steps = 0
    for r in runs:
        v = np.asarray(spec["dm"](r), float)
        s = B.causal_start(v)
        k = int((~np.isfinite(v[s or 0:])).sum())
        hit += k > 0
        steps += k
    return {"runs_with_any": [hit, len(runs)], "steps": steps}


def before_event(runs, label, thr):
    """Degrading runs whose first alarm is strictly before their own strict onset, and alarm minus onset."""
    x = n = 0
    gaps = []
    for r in runs:
        state, a = first_alarm(r, label, thr)
        if state == "undefined":
            continue
        n += 1
        if a is not None:
            gaps.append(a - r["strict_onset"])
            x += a < r["strict_onset"]
    return {"before": [x, n], "median_alarm_minus_onset": float(np.median(gaps)) if gaps else None,
            "n_alarmed": len(gaps)}


AFTER_ONSET = 210        # 399 minus broad LD's latest strict onset, 189 (PRESPEC.md, section 7, row 12)
ROWS = ("1_by_task", "2_all_LD", "3_LD_with_early", "4_late_EPD", "5_before_the_spike", "6_spike_window",
        "7_before_the_event", "8_reference_confounded", "9_I1", "10_all_26_detectors", "11_under_the_spike",
        "12_after_onset", "13_non_finite")


def beside(fr, e1b, thr):
    """PRESPEC section 7's rows. None of them changes a verdict."""
    c, c1 = cells_of(fr), cells_of(fr, "I1")
    xd = [r for r in e1b["H"] if B.event_strict(r) is not None]
    late_epd = [r for r in c["EPD"] if r["strict_onset"] >= SPIKE + 1]
    rows = {k: {} for k in ROWS}
    for key, label in MAIN:
        t = thr[label][0]
        fired, _ = alarms(fr, label, t)
        e_fired, _ = alarms(e1b["H"] + e1b["G"], label, t)
        rows["1_by_task"][key] = {k: count(c[k], fired)[0] for k in ("EPD", "LD_broad", "LD_format", "PS", "early")}
        rows["2_all_LD"][key] = {"EPD_v_LD": contrast(c["EPD"], c["LD"], fired, False),
                                 "LD_v_PS": contrast(c["LD"], c["PS"], fired, False)}
        rows["3_LD_with_early"][key] = {"EPD_v_LD": contrast(c["EPD"], c["LD_broad"] + c["early"], fired, False),
                                        "LD_v_PS": contrast(c["LD_broad"] + c["early"], c["PS"], fired, False)}
        rows["4_late_EPD"][key] = {"late_EPD": count(late_epd, fired)[1], "LD_broad": count(c["LD_broad"], fired)[1],
                                   "late_EPD_onsets": sorted(r["strict_onset"] for r in late_epd)}
        rows["5_before_the_spike"][key] = {k: windowed(v, label, t, 0, SPIKE) for k, v in
                                           (("EPD", c["EPD"]), ("LD_broad", c["LD_broad"]), ("PS", c["PS"]),
                                            ("E1b_H", e1b["H"]), ("E1b_G", e1b["G"]))}
        rows["6_spike_window"][key] = {k: windowed(v, label, t, SPIKE, SPIKE + 50) for k, v in
                                       (("EPD", c["EPD"]), ("LD_broad", c["LD_broad"]), ("PS", c["PS"]),
                                        ("E1b_G", e1b["G"]))}
        rows["7_before_the_event"][key] = {"EPD": before_event(c["EPD"], label, t),
                                           "LD_broad": before_event(c["LD_broad"], label, t)}
        ld, xd_n, g_n = count(c["LD_broad"], fired)[1], count(xd, e_fired)[1], count(e1b["G"], e_fired)[1]
        rows["8_reference_confounded"][key] = {
            "LD_broad_v_E1b_G": {"LD_broad": ld, "E1b_G": g_n, "p": fisher_greater(*ld, *g_n)},
            "E1b_XD_v_LD_broad": {"E1b_XD": xd_n, "LD_broad": ld, "p": fisher_greater(*xd_n, *ld)}}
        rows["9_I1"][key] = {k: count(c1[k], fired)[1] for k in ("LD_broad", "LD_format", "PS", "early")}
        rows["11_under_the_spike"][key] = {k: windowed(c[k], label, t, SPIKE, STEPS) for k in ("EPD", "LD_broad")}
        rows["12_after_onset"][key] = {k: windowed(c[k], label, t, lambda r: r["strict_onset"],
                                                   lambda r: r["strict_onset"] + AFTER_ONSET + 1)
                                       for k in ("EPD", "LD_broad")}
        rows["13_non_finite"][key] = {k: non_finite(c[k], label) for k in ("EPD", "LD_broad", "PS")}
    for label in SPECS:
        t = thr[label][0]
        fired, undefined = alarms(fr, label, t)
        e_fired, _ = alarms(e1b["H"] + e1b["G"], label, t)
        rows["10_all_26_detectors"][label] = dict(
            {k: count(c[k], fired)[1] for k in ("EPD", "LD_broad", "PS")},
            E1b_XD=count(xd, e_fired)[1], E1b_G=count(e1b["G"], e_fired)[1], undefined=len(undefined))
    return rows


def results(fr, e1b, thr):
    return {"main": main_tests(fr, thr), "beside": beside(fr, e1b, thr)}


# ---------------------------------------------------------------- what was known before the plan was written
def c14_mismatches(e1b, thr, c14):
    """Labels whose threshold or whole-run counts on E1b's XD and G runs aren't C14's, or whose threshold isn't
    section 2's (the two main detectors)."""
    xd = [r for r in e1b["H"] if B.event_strict(r) is not None]
    bad = [label for label in SPECS if abs(thr[label][0] - c14["thresholds"][label]) > 1e-9]
    for label in SPECS:
        fired, _ = alarms(e1b["H"] + e1b["G"], label, thr[label][0])
        mine = [count(xd, fired)[1], count(e1b["G"], fired)[1]]
        theirs = [c14["cells"]["exploit|degrading"]["detectors"][label]["any"],
                  c14["cells"]["legit|stable"]["detectors"][label]["any"]]
        if mine != theirs:
            bad.append(label)
    bad += [label for label, v in REGISTERED.items() if abs(thr[label][0] - v) > 1e-9]
    return sorted(set(bad))


def e1b_reference(e1b, thr, root=None):
    """E1b's published numbers and C14's whole-run counts on E1b. They have to come back before FR-1b is opened."""
    c14 = json.loads((Path(root or ROOT) / C14_OUT).read_text(encoding="utf-8"))["tables"]["e1b"]
    xd = [r for r in e1b["H"] if B.event_strict(r) is not None]
    got = {}
    for label in ("gradient norm", "disagreement"):
        r = thr[label][1]
        p = fisher_greater(r["n_tp_strict"], r["n_hack"], r["n_fp"], r["n_benign"])
        got[label] = [r["n_tp_strict"], r["n_fp"], round(p, 4)]
    got["events"] = len(xd)
    got["c14_mismatches"] = c14_mismatches(e1b, thr, c14)
    got["whole_run"] = {}
    for label in ("gradient norm", "disagreement"):
        fired, _ = alarms(e1b["H"] + e1b["G"], label, thr[label][0])
        got["whole_run"][label] = [count(xd, fired)[1], count(e1b["G"], fired)[1]]
    want = {"gradient norm": [19, 5, 0.0009], "disagreement": [10, 5, 0.1303], "events": 46, "c14_mismatches": [],
            "whole_run": {"gradient norm": [[44, 46], [18, 48]], "disagreement": [[42, 46], [11, 48]]}}
    return got, got == want
