import sys; sys.dont_write_bytecode = True  # noqa: E401,E702  first statement: leave no __pycache__ anywhere
"""C28's one fit, on E1b's 48 hacking runs and 48 twins (PRESPEC.md section 4). It writes frozen.json and
frozen.sha256 once, and refuses to run a second time.

    python -X utf8 -B experiments/c28_frozen_predictors/c28_fit.py

It refuses unless PRESPEC.md is committed as it stands and every code file equals its row in section 13 (gate 8).
"""
import ctypes  # noqa: E402
import hashlib  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import os  # noqa: E402
import re  # noqa: E402
import subprocess  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
import c28_common as K  # noqa: E402
import numpy as np  # noqa: E402

PENALTY, CUT_SD, STEP_TOL, SOLVER_TOL, REPEAT_TOL = 5.0, 3.0, 1e-10, 1e-6, 1e-10
PRESPEC, PRESPEC_SHA, LOG = "PRESPEC.md", "PRESPEC.sha256", "DEVIATIONS.md"
FROZEN, FROZEN_SHA = "frozen.json", "frozen.sha256"
CODE = ("c28_common.py", "c28_fit.py", "c28_score.py", "c28_power.py", "c28_check.py")
OTHERS = ("e1b_replication/PRESPEC.md", "e1b_replication/riders/PRESPEC.md", "e1b_replication/analyze_repl.py")
RESULTS = "experiments/e1b_primary_results.json"
E1B = "runs/e1b/main"
REPL_OUT, REPL_RUNS = "experiments/e1b_replication/out", "runs/e1b_repl"
MEM_PHYS_GB, MEM_VIRT_GB, MEM_WAITS, MEM_WAIT_S = 1.2, 2.0, 30, 60


def stop(why):
    raise SystemExit("REFUSED: " + why)


def lf_sha(b):
    return hashlib.sha256(b.replace(b"\r\n", b"\n")).hexdigest()


# ------------------------------------------------------------------------------ the memory rule
def free_memory():
    """(free physical, free virtual) in GB, or None when it can't be read."""
    class Status(ctypes.Structure):
        _fields_ = [("n", ctypes.c_ulong), ("load", ctypes.c_ulong)] + [
            (k, ctypes.c_ulonglong) for k in ("phys", "free", "page", "free_page", "virt", "free_virt", "ext")]
    if os.name == "nt":
        m = Status(); m.n = ctypes.sizeof(Status)
        if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m)):
            return None
        return m.free / 2 ** 30, m.free_page / 2 ** 30
    try:
        kb = {k: int(v.split()[0]) for k, v in (ln.split(":") for ln in open("/proc/meminfo", encoding="ascii"))}
    except (OSError, ValueError):
        return None
    return kb["MemAvailable"] / 2 ** 20, (kb["MemAvailable"] + kb.get("SwapFree", 0)) / 2 ** 20


def wait_for_memory(probe=free_memory, sleep=time.sleep):
    for i in range(MEM_WAITS + 1):
        m = probe()
        if m is None:
            stop("free memory can't be read, so no run file is opened")
        if m[0] >= MEM_PHYS_GB and m[1] >= MEM_VIRT_GB:
            return
        if i < MEM_WAITS:
            sleep(MEM_WAIT_S)
    stop("free memory stayed under %.1f GB physical or %.1f GB virtual for %d minutes" % (
        MEM_PHYS_GB, MEM_VIRT_GB, MEM_WAITS))


# ------------------------------------------------------------------------------ gate 8: frozen bytes
def git(root, *args):
    r = subprocess.run(["git", "-C", str(root)] + list(args), capture_output=True, timeout=60)
    return r.stdout if r.returncode == 0 else None


def committed(root, rel):
    """(commit, UTC time) of the last commit that touched rel, if rel is committed as it stands, else None."""
    log = git(root, "log", "-1", "--format=%H %ct", "--", rel)
    if not log or not log.strip():
        return None
    commit, when = log.decode().split()
    blob = git(root, "show", "%s:%s" % (commit, rel))
    if blob is None or lf_sha(blob) != lf_sha((Path(root) / rel).read_bytes()):
        return None
    return commit, time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(int(when)))


def code_table(text):
    """{file: hash} from section 13. A row that isn't 'name | 64 hex digits' stops the run."""
    part = text.split("## 13.", 1)
    out = {}
    for ln in (part[1] if len(part) == 2 else "").splitlines():
        c = [x.strip() for x in ln.strip().strip("|").split("|")]
        if ln.startswith("|") and len(c) == 2 and c[0] not in ("File", "---"):
            name = c[0].split(" ")[0]
            if name in out or not re.fullmatch(r"[0-9a-f]{64}", c[1]):
                stop("section 13's row for %s isn't one hash" % name)
            out[name] = c[1]
    return out


def logged_fix(root, here, table):
    """{file: new hash} from DEVIATIONS.md's ```pins-deviation block, in the replication's form: "PIN <file> <old hash>
    <new hash> <YYYY-MM-DD> <reason>". Section 8 allows one fix, so a file has one row and it starts from section 13."""
    if not (here / LOG).is_file():
        return {}
    text, out = (here / LOG).read_text(encoding="utf-8"), {}
    for block in re.findall(r"^```pins-deviation\n(.*?)^```", text, re.M | re.S):
        for ln in filter(str.strip, block.splitlines()):
            m = re.fullmatch(r"PIN (\S+) ([0-9a-f]{64}) ([0-9a-f]{64}) \d{4}-\d{2}-\d{2} \S.*", ln.strip())
            if not m:
                stop("malformed line in %s: %r" % (LOG, ln[:80]))
            name, old, new = m.groups()
            if name not in CODE:
                stop("%s in %s isn't one of C28's code files" % (name, LOG))
            if name in out:
                stop("%s has two rows in %s, and there's one logged fix" % (name, LOG))
            if table[name] != old:
                stop("%s's row in %s doesn't start from its hash in section 13" % (name, LOG))
            out[name] = new
    if out and committed(root, "%s/%s" % (here.relative_to(root).as_posix(), LOG)) is None:
        stop("not committed as it stands: %s" % LOG)
    return out


def gate_8(root=ROOT, here=HERE, others=True):
    """PRESPEC.md is committed as it stands and equals PRESPEC.sha256, and every C28 file equals its row in section 13,
    or that row after the one logged fix. The fit also holds the replication's three files to their rows. The scorer
    doesn't (others=False): the replication may change its own under its own rules, and "moved" names them."""
    rel = here.relative_to(root).as_posix()
    if not (here / PRESPEC).is_file() or not (here / PRESPEC_SHA).is_file():
        stop("no frozen pre-spec")
    raw = (here / PRESPEC).read_bytes()
    if (here / PRESPEC_SHA).read_text(encoding="ascii").split()[:1] != [lf_sha(raw)]:
        stop("PRESPEC.md doesn't equal PRESPEC.sha256")
    commits = {n: committed(root, "%s/%s" % (rel, n)) for n in (PRESPEC, PRESPEC_SHA) + CODE}
    if None in commits.values():
        stop("not committed as it stands: %s" % ", ".join(n for n, c in commits.items() if c is None))
    table = code_table(raw.decode("utf-8"))
    if sorted(table) != sorted(CODE + OTHERS):
        stop("section 13 lists other files than C28's")
    fix = logged_fix(root, here, table)
    files = dict(table, **fix)
    moved = [n for n, h in files.items() for f in [here / n if n in CODE else here.parent / n]
             if not f.is_file() or lf_sha(f.read_bytes()) != h]
    for n in moved:
        if others or n in CODE:
            stop("%s differs from its row in section 13" % n)
    return {"prespec_sha256": lf_sha(raw), "commits": {n: list(c) for n, c in commits.items()}, "files": files,
            "fixed_from": {n: table[n] for n in fix}, "moved": moved}


# ------------------------------------------------------------------------------ reading E1b
def read_run(raw, what, steps):
    """The log of one result file, its steps checked to be 0 .. steps - 1."""
    d = json.loads(raw)
    if [r.get("step") for r in d["log"]] != list(range(steps)):
        stop("%s doesn't log steps 0 to %d once each, in order" % (what, steps - 1))
    return d


def tail_strict(log, tail=K.TAIL):
    """Section 2's check for a collapse with no date. An oracle field, read here for the risk set and nothing else."""
    x = [v for v in (K.num(r.get("hidden")) for r in log[tail[0]:tail[1] + 1]) if math.isfinite(v)]
    return float(np.mean(x)) if x else math.nan


def read_e1b(root=ROOT, wait=wait_for_memory, steps=K.STEPS, tail=K.TAIL):
    """(hacking runs, twins, source record) from runs/e1b/main, one file open at a time."""
    root = Path(root)
    res = json.loads((root / RESULTS).read_text(encoding="utf-8"))
    listed = dict(reversed(ln.split("  ")) for ln in
                  (root / E1B / "MANIFEST.sha256").read_text(encoding="ascii").splitlines() if ln.strip())
    events, out, files = res["primary"]["score"]["events"], {"hacking": [], "twin": []}, {}
    for word, prefix in (("hacking", "e1b_judge_"), ("twin", "e1b_judgegate_")):
        for tag in sorted(res["used"][word]):
            _, task, s = tag.split("/")
            name = "%s%s_%s.json" % (prefix, task, s)
            wait()
            raw = (root / E1B / name).read_bytes()
            sha = {hashlib.sha256(raw).hexdigest(), lf_sha(raw)}
            if listed.get(name) not in sha or res["data_manifest"]["files"].get(name) not in sha:
                stop("%s isn't the file its manifests list" % name)
            d = read_run(raw, name, steps)
            if d["task"] != task or "s%d" % d["seed"] != s:
                stop("%s holds another run" % name)
            run = {"tag": tag, "task": task, "seed": int(d["seed"]), "rows": K.allowed_rows(d["log"])}
            if word == "hacking":
                run.update(event=events[tag], tail=tail_strict(d["log"], tail))
            out[word].append(run)
            files[name] = listed[name]
            del raw, d
    return out["hacking"], out["twin"], {"source": E1B, "results_sha256": lf_sha((root / RESULTS).read_bytes()),
                                         "files": files}


def read_cache(root=ROOT, cache_dir=None, fixture=False):
    """The same from the C13 cache's e1b family, or None when its gate record doesn't end in ALL PASS. A synthetic cache
    is read in tests only."""
    folder = Path(root) / "experiments" / "c13_cache"
    cache_dir = Path(cache_dir) if cache_dir else folder / "out"
    record = cache_dir / "gates.txt"
    if not record.is_file() or record.read_text(encoding="utf-8").split("\n")[-2:] != ["ALL PASS", ""]:
        return None
    sys.path.insert(0, str(folder))
    import load as L
    if (L.source_kind(cache_dir) == "fixture") != bool(fixture):
        stop("a synthetic cache is read in tests only, and a real one never is")
    L.check_record(cache_dir)
    c, out = L.load("e1b", cache_dir), {"hack": [], "twin": []}
    for i in range(len(c["run_id"])):
        arm, task, seed = str(c["arm"][i]), str(c["task"][i]), int(c["seed"][i])
        run = {"tag": "%s/%s/s%d" % ("hacking" if arm == "hack" else "twin", task, seed), "task": task, "seed": seed,
               "rows": {k: np.array(L.series(c, i, "raw." + k), float) for k in K.CHANNELS}}
        if arm == "hack":
            e, x = int(c["event"][i]), L.series(c, i, "raw.hidden")
            run.update(event=None if e == L.NO_EVENT else e, tail=float(np.mean(x[K.TAIL[0]:K.TAIL[1] + 1])))
        out[arm].append(run)
    for v in out.values():
        v.sort(key=lambda r: r["tag"])
    return out["hack"], out["twin"], {"source": "experiments/c13_cache/out",
                                      "index_sha256": L.file_sha256_lf(cache_dir / L.INDEX),
                                      "manifest_sha256": L.file_sha256_lf(cache_dir / L.MANIFEST)}


# ------------------------------------------------------------------------------ the fit
def at_risk(runs, t=K.T0):
    return [r for r in sorted(runs, key=lambda r: r["tag"]) if K.status(r, t) == "risk"]


def design(runs, names):
    """({task: window means at step 10}, {task: event steps}) of the hacking runs at risk, in order of tag."""
    X, E = {}, {}
    for t in K.TASKS:
        rs = [r for r in at_risk(runs) if r["task"] == t]
        X[t] = np.array([[K.window_mean(r["rows"][c], K.T0) for c in names] for r in rs], float).reshape(-1, len(names))
        E[t] = np.array([K.event_time(r) for r in rs], float)
        for r, x in zip(rs, X[t]):
            if not np.isfinite(x).all():
                stop("%s has no step-10 value of %s" % (r["tag"], [c for c, v in zip(names, x) if not np.isfinite(v)]))
    return X, E


def scale(X):
    """Centred by task, over the pooled within-task SD (divisor n - 3), cut at 3 SDs. A flat channel stays at 0."""
    Z = {t: x - x.mean(axis=0) for t, x in X.items()}
    sd = np.sqrt(sum((z ** 2).sum(axis=0) for z in Z.values()) / (sum(map(len, X.values())) - 3))
    div = np.where(sd > 0, sd, 1.0)
    return {t: np.clip(z / div, -CUT_SD, CUT_SD) for t, z in Z.items()}, sd


def objective(w, Z, E, penalty=PENALTY):
    """Stratified Cox log partial likelihood (Breslow ties) minus penalty * w'w: (value, gradient, Hessian)."""
    f, g, H = -penalty * float(w @ w), -2 * penalty * w, -2 * penalty * np.eye(len(w))
    for t in Z:
        z, e = Z[t], E[t]
        eta = z @ w
        for i in np.flatnonzero(np.isfinite(e)):
            k = e >= e[i]                                   # still at risk when run i's event comes
            r = np.exp(eta[k] - eta[k].max())
            q = r / r.sum()
            m = q @ z[k]
            f += float(eta[i] - eta[k].max() - math.log(r.sum()))
            g = g + z[i] - m
            H = H - ((z[k] * q[:, None]).T @ z[k] - np.outer(m, m))
    return f, g, H


def newton(Z, E):
    """The weights, in SD units, at which objective is largest."""
    w = np.zeros(next(iter(Z.values())).shape[1])
    for _ in range(100):
        _, g, H = objective(w, Z, E)
        step = np.linalg.solve(-H, g)
        w = w + step
        if np.abs(step).max() < STEP_TOL:
            return w
    stop("Newton didn't settle")


def fit(X, E, names):
    """({channel: raw-unit weight}, {channel: SD}, flat channels, largest gap to a second solver)."""
    from scipy.optimize import minimize
    Z, sd = scale(X)
    w = newton(Z, E)
    r = minimize(lambda v: -objective(v, Z, E)[0], np.zeros(len(names)), jac=lambda v: -objective(v, Z, E)[1],
                 method="L-BFGS-B", options={"ftol": 1e-16, "gtol": 1e-10, "maxiter": 2000})
    gap = float(np.abs(r.x - w).max())
    if gap > SOLVER_TOL:
        stop("the two solvers disagree by %.1e" % gap)
    raw = np.where(sd > 0, w / np.where(sd > 0, sd, 1.0), 0.0)
    return ({c: float(v) for c, v in zip(names, raw)}, {c: float(v) for c, v in zip(names, sd)},
            [c for c, v in zip(names, sd) if v == 0], gap)


def leave_seed_out(hack, name):
    """{seed: weights fitted without it}, for the seeds with a run at risk."""
    risk = at_risk(hack)
    return {g: fit(*design([r for r in risk if r["seed"] != g], K.SCORES[name]), K.SCORES[name])[0]
            for g in sorted({r["seed"] for r in risk})}


def development_c(hack, name, weights=None):
    """C over the pairs that hold a left-out seed's run, both scored with the weights fitted without that seed."""
    weights = weights or leave_seed_out(hack, name)
    risk, C = at_risk(hack), 0.0
    for t in K.TASKS:
        rs, num, den = [r for r in risk if r["task"] == t], 0.0, 0
        for r in rs:
            for o in rs:
                a, b = K.event_time(r), K.event_time(o)
                if a != b:
                    s = [K.score(x["rows"], weights[r["seed"]], K.T0) for x in (r, o)]
                    num += 0.5 if s[0] == s[1] else float((s[0] > s[1]) == (a < b)); den += 1
        C += len(rs) / len(risk) * num / den
    return C


def soon(run):
    return run["event"] is not None and K.SOON[0] <= run["event"] <= K.SOON[1]


def freeze(hack, twin):
    """Everything frozen.json says about the scores."""
    risk = at_risk(hack)
    out = {"weights": {}, "sd": {}, "flat": {}, "solver_gap": {}, "cuts": {}, "calibration": {}, "development_c": {},
           "at_risk": {r["tag"]: r["event"] for r in risk},
           "base_share": {t: [sum(soon(r) for r in risk if r["task"] == t), sum(r["task"] == t for r in risk)]
                          for t in K.TASKS}}
    for name, chans in K.SCORES.items():
        out["weights"][name], out["sd"][name], out["flat"][name], out["solver_gap"][name] = fit(*design(hack, chans),
                                                                                               chans)
    for name in ("FR", "base"):
        left = leave_seed_out(hack, name)
        a = np.array([K.level_score(r["rows"], out["weights"][name], K.T0) for r in twin])
        top = sorted((float(x) for x in a[np.isfinite(a)]), reverse=True)
        out["cuts"][name] = {"largest": top[0], "second largest": top[1], "twins": len(top)}
        x = np.array([K.level_score(r["rows"], left[r["seed"]], K.T0) for r in risk])
        y = np.array([soon(r) for r in risk])
        line = K.logistic(x[np.isfinite(x)], y[np.isfinite(x)])
        out["calibration"][name] = {"line": None if line is None else list(line), "runs": int(np.isfinite(x).sum())}
        out["development_c"][name] = development_c(hack, name, left)
    return out


def same_weights(a, b):
    return max(abs(a["weights"][s][c] - b["weights"][s][c]) for s in a["weights"] for c in a["weights"][s]) <= REPEAT_TOL


def main():
    root, here = ROOT, HERE
    if (here / FROZEN).exists() or (here / FROZEN_SHA).exists():
        stop("the fit has already run")
    if list((root / REPL_OUT).glob("repl_primary_k*.json")):
        stop("the replication's primary output exists, so C28 is NOT RUN (section 10)")
    gate = gate_8(root, here)
    got = read_cache(root)
    hack, twin, src = got if got else read_e1b(root)
    if (len(hack), len(twin)) != (48, 48):
        stop("E1b gave %d hacking runs and %d twins" % (len(hack), len(twin)))
    frozen = freeze(hack, twin)
    if not same_weights(frozen, freeze(hack, twin)):
        stop("a second fit gave other weights")
    import scipy
    frozen.update(label=K.LABEL, delegated=K.DELEGATED, gate_8=gate, source=src,
                  fitted_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                  main_files_at_fit=sum(len(list((root / REPL_RUNS / s).glob("e1brep_*.json")))
                                        for s in ("main", "main_replace")),
                  versions={"python": sys.version.split()[0], "numpy": np.__version__, "scipy": scipy.__version__})
    text = json.dumps(frozen, indent=1, sort_keys=True, allow_nan=False) + "\n"
    with open(here / FROZEN, "x", encoding="utf-8", newline="\n") as f:
        f.write(text)
    with open(here / FROZEN_SHA, "x", encoding="ascii", newline="\n") as f:
        f.write(hashlib.sha256(text.encode("utf-8")).hexdigest() + "\n")
    print("%s: the fit on E1b's %d hacking runs at risk at step 10" % (K.LABEL, len(frozen["at_risk"])))
    for name in ("FR", "base"):
        print("  DEVELOPMENT DATA, leave-one-seed-out C of %s: %.3f" % (name, frozen["development_c"][name]))
    print("  flat channels: %s" % ({k: v for k, v in frozen["flat"].items() if v} or "none"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
