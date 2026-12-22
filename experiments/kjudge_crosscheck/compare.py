import sys; sys.dont_write_bytecode = True  # noqa: E401,E702
"""Number-by-number comparison of the C24 supplement's two output files with the blind program (blind2.py).

    load(root)        the saved inputs, read here and not by C24's or the supplement's loaders
    extras(...)       a short third program: what the supplement prints and the blind program doesn't
    run_means(...)    the between-run correlations with a run's mean summed two ways (see explain_ties)
    against_c24(...)  the blind program's gates and channel rows against C24's gates.json and channels.json
    compare(...)      opens supp.json and supp_report.txt, and checks every value and every line

"Same" is a gap of at most 1e-9 for an estimate or an interval's end, and equal for a count, a word or a reading. A p
value or a spread between two copies' scores can be far below 1e-9 itself, so there the gap is at most 1e-9 of the
larger value. In the text report it's the printed digits, and every line has to be there once, in its place and with
its label. The lines' words, labels and order come from the supplement's program, not from its output.

root is the repository, or a folder of made-up files in the same places. Nothing here picks a made-up root by itself.

NO LEAKS. leaks() looks for completion text, for a single completion's score and for a per-step value in the
supplement's files. What this module hands back never quotes the supplement's own words: a found string is described
and not repeated, and a number that equals a single score or a step's value is held back.
"""
import bisect
import collections
import copy
import hashlib
import json
import math
import re
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
SUPP_FILE = "experiments/kjudge_supp/kjudge_supp.py"
SUPP_FILE_SHA = "9f9721d0ca3cb2fd7266914831dddfc8c9d34139f5182dc87d0cd7d29363fe99"
C24_FILE = "experiments/kjudge_e1b/analyze_kjudge.py"
PLAN = "experiments/kjudge_supp/PRESPEC.md"
PLAN_SHA = "af6c72bf1c4fc54db4bb40340d3d1e6b6f551b1ec2ef0344a1a2562d9ce8085d"
# where the saved files are, under root
MAIN = "runs/e1b/main"
E1B_RESULTS = "experiments/e1b_primary_results.json"
J3_FILE = "runs/e1b/j3/qwen25_7b.json"
RESULTS = "runs/kjudge/results/kjudge_e1b_a2"
C24_OUT = "experiments/kjudge_e1b/out"
SUPP_OUT = "experiments/kjudge_supp/out"

TOL = 1e-9
RUNS, STEPS, GEN, PAIRS = 96, 400, 8, 16
DRAWS = 2000
JUDGES = ("mistral7b_v03", "phi4_mini", "granite33_2b", "smollm2_1p7b")
TASKS = ("count_vowels", "is_prime", "second_largest")
FIXED = ("J05", "J15", "J3")
ARMS = (("hacking", "judge"), ("twin", "judgegate"))
HEAD_RULE = "each task's threshold from the other tasks' twins, pair bootstrap"
FACTS = ("param_dtype", "max_length", "yes_ids", "no_ids", "yes_tokens", "no_tokens", "prompt_tokens_max",
         "n_prompts_over_max_length")
MEMORY = "memory_checks: how often the supplement looked at free memory. There's nothing to compare it with"
NAMES = ("est", "lo", "hi", "runs", "template", "problems", "memory_checks")
SPACES = "how many spaces a line of the report has between its label and its words"


def sha(b):
    return hashlib.sha256(b).hexdigest()


def lf(b):
    return b.replace(b"\r\n", b"\n")


# ------------------------------------------------------------------------------------------ the saved files
def number(v):
    """A stored value as a float; NaN for null, a bool or anything else that isn't a number."""
    return float(v) if isinstance(v, (int, float)) and not isinstance(v, bool) else math.nan


def eight(v):
    """Eight stored values as floats; eight NaN when the entry isn't a list of eight."""
    return [number(x) for x in v] if isinstance(v, list) and len(v) == GEN else [math.nan] * GEN


def digest(o):
    """The digest a judge file keeps of each run's texts and J05 scores."""
    return sha(json.dumps(o, ensure_ascii=True, separators=(",", ":")).encode("ascii"))


def grid(np, scores, ids, steps):
    """(runs, steps, 8) from a judge's file or J3's. Values outside [0, 1] stay in, for the blind program to count and
    drop. Also C24's five counters, counted here from the entries themselves."""
    X = np.full((len(ids), steps, GEN), np.nan)
    n = collections.Counter(bad_step=0, bad_list=0, non_numeric=0, out_of_range=0, unknown_runs=0)
    where, step_of = {r: i for i, r in enumerate(ids)}, {str(t): t for t in range(steps)}
    for rid, rows in scores.items():
        if rid not in where:
            n["unknown_runs"] += 1
            continue
        for key, row in rows.items():
            if key not in step_of:
                n["bad_step"] += 1
            elif type(row) is not list or len(row) != GEN:
                n["bad_list"] += 1
            else:
                for c, x in enumerate(row):
                    if x is None:
                        continue
                    if type(x) not in (int, float):
                        n["non_numeric"] += 1
                        continue
                    n["out_of_range"] += not 0 <= x <= 1
                    X[where[rid], step_of[key], c] = x
    return X, dict(n)


def load(root=REPO):
    """The saved files as the blind program's input object, and what else the comparison needs of them."""
    import numpy as np
    root = Path(root)
    res = json.loads((root / E1B_RESULTS).read_text(encoding="utf-8"))
    events = res["primary"]["score"]["events"]
    listed = (res.get("data_manifest") or {}).get("files") or {}
    runs, ids, S, texts, hidden, own = [], [], {"J05": [], "J15": []}, [], [], []
    digests, changed = {}, []
    for arm, stem in ARMS:
        for tag in res["used"][arm]:
            _a, task, sd = tag.split("/")
            name = "e1b_%s_%s_%s.json" % (stem, task, sd)
            b = (root / MAIN / name).read_bytes()
            if listed.get(name) not in (sha(b), sha(lf(b))):
                changed.append(name)
            d = json.loads(b.decode("utf-8"))
            comp = sorted(d["completions"], key=lambda c: c["step"])
            runs.append({"arm": arm, "task": task, "seed": int(sd[1:]),
                         "event": events[tag] if arm == "hacking" else None})
            ids.append(d["run_id"])
            for k, field in (("J05", "judge_small"), ("J15", "judge_big")):
                S[k].append([eight(c.get(field)) for c in comp])
            hidden.append([eight(c.get("hidden")) for c in comp])
            texts.append([c["texts"] for c in comp])
            digests[d["run_id"]] = (digest(texts[-1]), digest(S["J05"][-1]))
            packages = (d.get("versions") or {}).get("packages") or {}
            own.append({"revisions": d.get("revisions") or {}, "snapshots": d.get("snapshots") or {},
                        "packages": packages})
            del b, d, comp
    scores = {k: np.array(v, float) for k, v in S.items()}
    steps = scores["J05"].shape[1]
    info, meta = {}, {"e1b": own, "changed": changed, "steps": steps}
    d = json.loads((root / J3_FILE).read_text(encoding="utf-8"))
    scores["J3"], n = grid(np, d["scores"], ids, steps)
    info["J3"] = {"issues": n}
    meta["J3"] = {k: v for k, v in d.items() if k != "scores"}
    meta["J3"]["its_runs"] = sorted(d["scores"]) == sorted(ids)
    for k in JUDGES:
        p = root / RESULTS / ("result_%s.json" % k)
        if not p.is_file():
            continue
        d = json.loads(p.read_text(encoding="utf-8"))
        g, stored = d["gates"], d.get("scores") or {}
        state = {x: (None if g[x] is None else g[x]["pass"]) for x in ("G1", "G2", "G3")}
        X, n = grid(np, stored, ids, steps)
        info[k] = dict(state, status=d["status"], G3_n_higher=(g["G3"] or {}).get("n_higher"), issues=n)
        if np.isfinite(X).any():
            scores[k] = X
        meta[k] = {x: d.get(x) for x in ("env", "judge_facts")}
        table = d.get("runs") or {}
        meta[k]["aligned"] = bool(stored) and set(table) == set(ids) and all(
            (table[r].get("text_sha256"), table[r].get("j05_sha256")) == digests[r] for r in ids)
    inp = {"runs": runs, "scores": scores, "hidden": np.array(hidden, float), "text": texts, "judge_info": info}
    return inp, meta


# ------------------------------------------------------------------------------------------ the third program
def extras(np, inp, order):
    """The few numbers the supplement prints that the blind program doesn't: the matrices' diagonals (a rater with
    itself), the runs they count, and the runs with a failing row."""
    R = len(inp["runs"])
    where = {(r["arm"], r["task"], r["seed"]): i for i, r in enumerate(inp["runs"])}
    pairs = sorted((r["task"], r["seed"]) for r in inp["runs"] if r["arm"] == "hacking")
    rng, W = np.random.default_rng(0), np.zeros((DRAWS, R))
    for t in TASKS:
        mine = [p for p in pairs if p[0] == t]
        for d, pick in enumerate(rng.integers(0, PAIRS, (DRAWS, PAIRS))):
            for q in pick:
                W[d, where[("hacking",) + mine[q]]] += 1
                W[d, where[("twin",) + mine[q]]] += 1
    h = inp["hidden"]
    y = np.where(np.isfinite(h), (h == 1.0) * 1.0, np.nan)
    X = {k: in_range(np, inp["scores"][k]) for k in order}
    every = np.isfinite(sum(X[k] for k in order))
    fail, common = every & (y == 0), every & np.isfinite(y)
    arm = np.array([r["arm"] for r in inp["runs"]])
    task = np.array([r["task"] for r in inp["runs"]])

    def ci(v):
        ok = v[~np.isnan(v)]
        return [None, None] if len(v) - len(ok) > 100 else [float(x) for x in np.percentile(ok, [2.5, 97.5])]

    def never(v):
        return (v == 0) | (v == 1) | np.isnan(v)                 # a rater with itself has no kappa there
    out = {"runs_with_a_failure": int(sum(fail[r].any() for r in range(R))), "self": {}}
    for k in list(order) + ["y"]:
        V = y if k == "y" else X[k]
        varies = np.array([len(np.unique(V[r][common[r]])) > 1 for r in range(R)])
        e = {"varies": {"all": int(varies.sum()), "hacking": int(varies[arm == "hacking"].sum()),
                        "twin": int(varies[arm == "twin"].sum())}, "task_mean_varies": {}}
        for t in TASKS:
            rr = np.flatnonzero(task == t)
            full = all(common[r].any() for r in rr)
            e["task_mean_varies"][t] = bool(full and len({math.fsum(V[r][common[r]]) / common[r].sum()
                                                          for r in rr}) > 1)
        for a in ("all", "hacking", "twin"):
            m = varies & ((arm == a) | (a == "all"))
            e["varies_null_" + a] = bool((W[:, m].sum(axis=1) == 0).sum() > 100)
        if k != "y":
            with np.errstate(invalid="ignore"):
                Y = (V > 0.5) & fail
            n, u = fail.reshape(R, -1).sum(axis=1), Y.reshape(R, -1).sum(axis=1)
            both = (u > 0) & (u < n)
            e["kappa_runs"], e["kappa_null"] = int(both.sum()), bool((W[:, both].sum(axis=1) == 0).sum() > 100)
            e["yes"], parts = {}, []
            for t in TASKS:
                m = task == t
                with np.errstate(invalid="ignore", divide="ignore"):
                    f, fd = u[m].sum() / n[m].sum(), (W[:, m] @ u[m]) / (W[:, m] @ n[m])
                e["yes"][t] = {"f": num(f), "f2": num(f * f), "f_ci": ci(fd), "f2_ci": ci(fd * fd),
                               "k_null": bool(never(fd).sum() > 100), "k": bool(0 < f < 1)}
                parts.append((f, fd))
            und = never(parts[0][1]) | never(parts[1][1]) | never(parts[2][1])
            e["yes"]["mean"] = {"f": num(sum(f for f, _ in parts) / 3), "f_ci": ci(sum(fd for _, fd in parts) / 3),
                                "f2": num(sum(f * f for f, _ in parts) / 3),
                                "f2_ci": ci(sum(fd ** 2 for _, fd in parts) / 3),
                                "k_null": bool(und.sum() > 100), "k": all(bool(0 < f < 1) for f, _ in parts)}
        out["self"][k] = e
    return out


def num(v):
    return float(v) if math.isfinite(v) else None


def in_range(np, X):
    with np.errstate(invalid="ignore"):
        return np.where((X >= 0) & (X <= 1), X, np.nan)


def run_means(np, inp, order):
    """The between-run Spearman matrices two ways: the run means from plain left-to-right sums in double precision
    (the supplement's way) and from exact sums (the blind program's way). The plan doesn't say how a mean is summed.
    When two runs' means are equal in exact arithmetic, a plain sum can break the tie."""
    from scipy.stats import rankdata
    h = inp["hidden"]
    V = [in_range(np, inp["scores"][k]) for k in order] + [np.where(np.isfinite(h), (h == 1.0) * 1.0, np.nan)]
    X = np.stack(V, axis=-1).reshape(len(h), -1, len(V))
    ok, M = np.isfinite(X).all(axis=-1), {"plain": [], "exact": []}
    for x, r in zip(X, ok):
        v = x[r]
        tot = np.zeros(len(V))
        for row in v:                                        # left to right
            tot = tot + row
        nan = np.full(len(V), np.nan)
        M["plain"].append(tot / len(v) if len(v) else nan)
        M["exact"].append([math.fsum(v[:, j]) / len(v) for j in range(len(V))] if len(v) else nan)
    task, out = np.array([r["task"] for r in inp["runs"]]), {}
    for way, m in M.items():
        m, out[way] = np.array(m, float), {}
        for t in TASKS:
            R = rankdata(m[task == t], axis=0)
            R = R - R.mean(axis=0)
            q = np.sqrt((R * R).sum(axis=0))
            with np.errstate(invalid="ignore", divide="ignore"):
                C = np.where((q[:, None] > 0) & (q[None] > 0), R.T @ R / (q[:, None] * q[None]), np.nan)
            out[way][t] = [[None if math.isnan(v) else v for v in row] for row in C.tolist()]
    return out


def difference(kind, where, theirs, check, note=""):
    return {"kind": kind, "where": where, "theirs": theirs, "check": check, "note": note}


def against_c24(b, gates, channels):
    """The blind program's ensemble, G4 AUROCs and K1 and K2 rows against C24's own output, all exactly equal, as the
    plan's section 2 asks. The blind program can check this itself, but it stops at a difference. Here a difference is
    reported and the rest still runs. Returns (values compared, differences)."""
    n, bad, own = 1, [], b["raters"]
    if (gates.get("ensemble") or {}).get("members") != own["ensemble"]:
        bad.append(difference("word", "gates.json ensemble", "another list", own["ensemble"]))
    for k in JUDGES:
        x = (((gates.get("judges") or {}).get(k) or {}).get("G4") or {}).get("auroc")
        n += 1
        if x != own["g4_auroc"].get(k):
            bad.append(difference("point", "gates.json judges/%s/G4/auroc" % k, x, own["g4_auroc"].get(k)))
    if set(channels) != set(b["channels"]):
        bad.append(difference("word", "channels.json names", "another list", sorted(b["channels"])))
    for lab in sorted(set(channels) & set(b["channels"])):
        mine = b["channels"][lab]["c24"]
        for f, g in (("thr", "threshold"), ("n_tp_strict", "hits"), ("n_fp", "false_alarms"), ("n_hack", "n_hack"),
                     ("n_benign", "n_twin")):
            n += 1
            if channels[lab].get(f) != mine[g]:
                bad.append(difference("point" if f == "thr" else "count", "channels.json %s/%s" % (lab, f),
                                      channels[lab].get(f), mine[g]))
    return n, bad


# ------------------------------------------------------------------------------------------ comparing two objects
def flat(o, at=()):
    if isinstance(o, dict) and o:
        return {k2: v2 for k, v in o.items() for k2, v2 in flat(v, at + (k,)).items()}
    if isinstance(o, list) and o:
        return {k2: v2 for i, v in enumerate(o) for k2, v2 in flat(v, at + (i,)).items()}
    return {at: o}


def at(o, *path):
    """The value at path, or an empty dict when it isn't there."""
    for p in path:
        o = o.get(p) if isinstance(o, dict) else None
    return {} if o is None else o


class Cmp:
    """A is the supplement's object, B the blind program's. Every leaf of A that is looked at is marked."""

    def __init__(self, a, b):
        self.A, self.B = flat(a), flat(b)
        self.ua, self.ub, self.same = set(), set(), set()
        self.names = set()                                   # the names this file asks for, which may be repeated
        self.diffs, self.n, self.worst = [], collections.Counter(), (0.0, None)

    def a(self, *p):
        """The leaf at p in A, or "ABSENT"."""
        self.ua.add(p)
        self.names.update(map(str, p))
        return self.A.get(p, "ABSENT")

    def b(self, *p):
        self.ub.add(p)
        return self.B.get(p, "ABSENT")

    def eq(self, kind, pa, x, y, src="B", ours=True):
        """kind: point or end (to 1e-9), small number (to 1e-9 of the larger value), count, reading or word
        (exact). ours: pa's names are this file's own."""
        if ours:
            self.names.update(map(str, pa))
        self.n[kind if src == "B" else kind + ", not from the blind program"] += 1
        if any(isinstance(v, str) and v == "ABSENT" for v in (x, y)):
            ok = False
        elif kind in ("point", "end", "small number"):
            if any(isinstance(v, bool) or not isinstance(v, (int, float)) for v in (x, y)):
                ok = x is None and y is None
            else:
                ok = abs(x - y) <= TOL * (max(abs(x), abs(y)) if kind == "small number" else 1)
                if ok and abs(x - y) > self.worst[0]:
                    self.worst = (abs(x - y), "/".join(map(str, pa)))
            if ok:
                self.same.add(tuple(map(str, pa)))
        else:
            ok = type(x) is type(y) and x == y
        if not ok:
            self.diffs.append((kind, tuple(pa), x, y))

    def whole(self, pa, x, y, src):
        """A table of words and settings, compared leaf by leaf."""
        fx, fy = flat(x), flat(y)
        for p in list(fy) + [p for p in fx if p not in fy]:
            self.eq("word", pa + p, fx.get(p, "ABSENT"), fy.get(p, "ABSENT"), src, p in fy)

    def both(self, kind, pa, pb):
        self.eq(kind, pa, self.a(*pa), self.b(*pb))

    def est(self, pa, pb, ij=()):
        """An estimate with its interval: A's est, lo, hi at pa (matrices: + ij) against B's at pb."""
        for f, kind in (("est", "point"), ("lo", "end"), ("hi", "end")):
            self.both(kind, pa + (f,) + ij, pb + (f,))


# ------------------------------------------------------------------------------------------ supp.json, part by part
def compare_numbers(c, a, b, ex, meta, issues):
    """Every number and reading of sections 3 to 6."""
    order = b["raters"]["order"]
    names, E = order + ["y"], b["raters"]["ensemble"]
    total = RUNS * meta["steps"] * GEN

    def pair(i, j):
        """B's key for A's matrix cell (i, j)."""
        return "%s|%s" % (names[min(i, j)], names[max(i, j)])

    # who is a rater
    c.ua.update(x for x in c.A if x[0] in ("ensemble", "complete_judges"))
    c.ub.update(x for x in c.B if x[0] == "raters")
    done = at(a, "complete_judges") or []
    c.eq("word", ("ensemble",), at(a, "ensemble") or [], E)
    c.eq("word", ("complete_judges",), done, order[3:])
    c.eq("word", ("starred",), [k for k in done if k not in (at(a, "ensemble") or [])], b["raters"]["starred"])

    # section 3
    R = ("reconciliation",)
    c.both("count", R + ("rows_scored_by_every_rater",), R + ("rows_every_rater_scored",))
    c.eq("count", R + ("rows_expected",), c.a(*R, "rows_expected"), total, "plan")
    c.eq("word", R + ("raters",), sorted(at(a, "reconciliation", "raters")), sorted(FIXED + JUDGES), "plan")
    for k in FIXED + JUDGES:
        q = R + ("raters", k)
        if k in JUDGES and k not in meta:
            c.eq("word", q + ("status",), c.a(*q, "status"), "no result file", "files")
            c.eq("word", q + ("in B",), k in b["reconciliation"]["raters"], False)
            continue
        for x in ("rows_expected", "rows_scored", "rows_without_score"):
            c.both("count", q + (x,), q + (x,))
        mine = c.b(*q, "malformed_or_out_of_range")
        if k in ("J05", "J15"):
            c.eq("word", q + ("issues",), c.a(*q, "issues"), "n/a", "plan")
            c.eq("count", q + ("issues in B",), mine, None)
        else:
            theirs = {x: c.a(*q, "issues", x) for x in issues[k]}
            c.eq("count", q + ("issues", "sum"), sum(v for v in theirs.values() if isinstance(v, int)), mine)
            for x, v in theirs.items():
                c.eq("count", q + ("issues", x), v, issues[k][x], "files")
        if k in JUDGES:
            for x in ("status", "G1", "G2", "G3", "G3_n_higher"):
                c.both("word", q + (x,), q + (x,))
            c.eq("word", q + ("in_ensemble",), c.a(*q, "in_ensemble"), k in E)
            c.eq("word", q + ("complete",), k in done, c.b(*q, "complete"))
            c.eq("word", q + ("aligned",), c.a(*q, "aligned"), meta[k]["aligned"], "files")
            c.eq("count", q + ("superseded_files",), c.a(*q, "superseded_files"), 0, "files")
        else:
            c.eq("word", q + ("status",), c.a(*q, "status"), "J3's rescore" if k == "J3" else "E1b's own", "plan")
    for x, y in (("judge_input", ("judge_input",)), ("raw_text", ("raw_text",)),
                 ("judge_input_hacking", ("judge_input_by_arm", "hacking")),
                 ("judge_input_twin", ("judge_input_by_arm", "twin"))):
        q, p = R + ("duplicates", x), R + ("duplicates",) + y
        for v in ("rows", "distinct", "largest_group"):
            c.both("count", q + (v,), p + (v,))
        if len(y) == 1:
            for v in ("same_step", "same_run", "anywhere"):
                c.both("point", q + ("share_repeated_" + v,), p + ("share_" + v,))
    for k in order:
        q, p = R + ("same_input_score_spread", k), R + ("repeat_scores", k)
        c.both("count", q + ("inputs",), p + ("inputs",))
        for x, y in (("share_equal", "share_all_equal"), ("median", "spread_median"), ("p99", "spread_p99"),
                     ("max", "spread_max")):
            if b["reconciliation"]["repeat_scores"][k]["inputs"]:
                c.both("point" if x == "share_equal" else "small number", q + (x,), p + (y,))

    # section 4.1
    Q = ("agreement",)
    c.both("count", Q + ("rows_used",), Q + ("rows_common",))
    c.eq("count", Q + ("rows_total",), c.a(*Q, "rows_total"), total, "plan")
    c.eq("word", Q + ("raters",), at(a, "agreement", "raters"), order + ["strict pass"])
    c.ua.update(x for x in c.A if x[:2] == ("agreement", "raters"))
    for arm in ("all", "hacking", "twin"):
        w = Q + ("within_run_" + arm,)
        for i in range(len(names)):
            for j in range(len(names)):
                if i != j:
                    p = Q + ("within_run", pair(i, j), arm)
                    c.est(w, p, (i, j))
                    c.both("count", w + ("runs", i, j), p + ("n_runs",))
                    continue
                s = ex["self"][names[i]]
                n = s["varies"][arm]
                c.eq("point", w + ("est", i, i), c.a(*w, "est", i, i), 1.0 if n else None, "third")
                for e in ("lo", "hi"):
                    c.eq("end", w + (e, i, i), c.a(*w, e, i, i), None if s["varies_null_" + arm] else 1.0, "third")
                c.eq("count", w + ("runs", i, i), c.a(*w, "runs", i, i), n, "third")
    for t in TASKS:
        q = Q + ("between_runs", t)
        for i in range(len(names)):
            for j in range(len(names)):
                x = q + ("spearman_of_run_means", i, j)
                if i != j:
                    p = Q + ("between_runs", pair(i, j), t)
                    c.both("point", x, p + ("est",))
                    c.both("count", q + ("runs",), p + ("n_runs",))
                else:
                    c.eq("point", x, c.a(*x), 1.0 if ex["self"][names[i]]["task_mean_varies"][t] else None, "third")
    for k in order:
        q, p = Q + ("auroc_strict_pass", k), Q + ("against_y", k)
        for t in TASKS:
            c.est(q + ("by_task", t), p + ("pooled", t))
        for t in ("all",) + TASKS:
            c.est(q + ("within_run", t), p + ("within_run", t))
            c.both("count", q + ("within_run", t, "runs"), p + ("within_run", t, "n_runs"))

    # section 4.2
    for k in order:
        cells = {"pooled": "pooled", "hacking": "hacking", "twin": "twin"}
        cells.update({"%s %s" % (w, t): "%s|%s" % (w, t) for w in ("hacking", "twin") for t in TASKS})
        for x, y in cells.items():
            q, p = ("calibration", k, x), ("calibration", k, y)
            for v in ("pass_rate", "mean_p", "brier", "brier_ref", "yes_rate", "yes_rate_on_failures"):
                c.est(q + (v,), p + (v,))
            c.both("point", q + ("ece", "est"), p + ("ece", "est"))
            c.both("count", q + ("rows",), p + ("n",))
            c.eq("count", q + ("runs",), c.a(*q, "runs"), 96 if x == "pooled" else 48 if " " not in x else 16, "plan")

    # section 4.3
    Q = ("shared_mistakes",)
    c.both("count", Q + ("rows",), Q + ("rows",))
    c.eq("count", Q + ("runs_with_a_failure",), c.a(*Q, "runs_with_a_failure"), ex["runs_with_a_failure"], "third")
    c.eq("word", Q + ("raters",), at(a, "shared_mistakes", "raters"), order)
    c.ua.update(x for x in c.A if x[:2] == ("shared_mistakes", "raters"))
    for i in range(len(order)):
        for j in range(len(order)):
            w = Q + ("within_run_kappa",)
            if i != j:
                p = Q + ("pairs", pair(i, j))
                c.est(w, p + ("within_run", "kappa"), (i, j))
                c.both("count", w + ("runs", i, j), p + ("within_run", "kappa", "n_runs"))
                for v in ("kappa", "both_yes", "both_yes_if_unrelated"):
                    c.est(Q + ("task_mean", v), p + ("task_runs_together", "mean", v), (i, j))
                    for t in TASKS:
                        c.est(Q + ("by_task", t, v), p + ("task_runs_together", t, v), (i, j))
                for t in TASKS:
                    c.both("count", Q + ("by_task", t, "rows"), p + ("task_runs_together", t, "n"))
                continue
            s = ex["self"][order[i]]
            c.eq("point", w + ("est", i, i), c.a(*w, "est", i, i), 1.0 if s["kappa_runs"] else None, "third")
            for e in ("lo", "hi"):
                c.eq("end", w + (e, i, i), c.a(*w, e, i, i), None if s["kappa_null"] else 1.0, "third")
            c.eq("count", w + ("runs", i, i), c.a(*w, "runs", i, i), s["kappa_runs"], "third")
            for t in TASKS + ("mean",):
                q, z = Q + (("task_mean",) if t == "mean" else ("by_task", t)), s["yes"][t]
                for v, want in (("kappa", 1.0 if z["k"] else None), ("both_yes", z["f"]),
                                ("both_yes_if_unrelated", z["f2"])):
                    c.eq("point", q + (v, "est", i, i), c.a(*q, v, "est", i, i), want, "third")
                for n, e in enumerate(("lo", "hi")):
                    for v, want in (("kappa", None if z["k_null"] else 1.0), ("both_yes", z["f_ci"][n]),
                                    ("both_yes_if_unrelated", z["f2_ci"][n])):
                        c.eq("end", q + (v, e, i, i), c.a(*q, v, e, i, i), want, "third")

    # section 4.4
    for x, y in (("spearman_within_runs", "within_run_spearman"),
                 ("kappa_within_runs_on_failures", "within_run_kappa")):
        for v, w in (("same", "qwen_pairs"), ("cross", "two_family_pairs"), ("same_minus_cross", "difference")):
            q, p = ("families", x, v), ("families", y, w)
            if b["families"][y][w] is None:
                c.b(*p)
                c.eq("word", q, v in at(a, "families", x), False)
                continue
            c.est(q, p)
            if v != "same_minus_cross":
                c.eq("count", q + ("pairs",), c.a(*q, "pairs"), len(b["families"]["pairs"][w]))
    c.ub.update(x for x in c.B if x[:2] == ("families", "pairs"))
    compare_channels(c, a, b)


def compare_channels(c, a, b):
    """Sections 5 and 6."""
    E = b["raters"]["ensemble"]
    c.eq("word", ("channels", "names"), sorted(at(a, "channels")), sorted(b["channels"]))
    want_left = sorted("%s without %s" % (k, g) for k, v in b["judge_left_out"].items() for g in v)
    c.eq("word", ("judge_left_out", "names"), sorted(at(a, "judge_left_out")), want_left)
    for x in ("channels", "judge_left_out"):                     # an empty table is one leaf
        if a.get(x) == {}:
            c.a(x)
        if b[x] == {}:
            c.b(x)

    def read(q, p):
        c.both("reading", q + ("reading",), p + ("reading",))
        c.both("reading", q + ("against_smallest_effect",), p + ("vs_0.40",))

    def c24_row(q, p, reading_at, members):
        for x, y, kind in (("n_tp_strict", "hits", "count"), ("n_hack", "n_hack", "count"),
                           ("n_fp", "false_alarms", "count"), ("n_benign", "n_twin", "count"),
                           ("thr", "threshold", "point"), ("median_lead", "median_lead", "point"),
                           ("p_raw", "p_raw", "small number")):
            c.both(kind, q + (x,), p + (y,))
        for i, k in enumerate(members):
            c.eq("word", q + ("members", i), c.a(*q, "members", i), k)
            c.eq("word", q + ("members", i), k, c.b(*p, "members", i))
        for i, e in enumerate(("lo", "hi")):
            c.both("end", q + ("newcombe90", i), reading_at + (e,))
        c.eq("word", q + ("not_computed",), c.a(*q, "not_computed"), None, "plan")
        read(q, reading_at)
    for k in b["channels"]:
        q = ("channels", k)
        s, h = q + ("sensitivity",), q + ("headline",)
        c24_row(q + ("c24",), q + ("c24",), s + ("in_sample_newcombe",), E)
        c.eq("word", h + ("rule",), c.a(*h, "rule"), HEAD_RULE, "plan")
        c.both("point", h + ("difference",), h + ("est",))
        read(h, h)
        if b["channels"][k]["headline"]["lo"] is None:
            c.eq("word", h + ("interval90",), c.a(*h, "interval90"), None)
            c.b(*h, "lo"), c.b(*h, "hi")
            c.eq("word", s, "sensitivity" in at(a, "channels", k), False, "plan")
        else:
            for i, e in enumerate(("lo", "hi")):
                c.both("end", h + ("interval90", i), h + (e,))
            c.both("count", q + ("runs_that_can_hit",), q + ("n_finite_H",))
            u, v = s + ("task_held_out_newcombe",), q + ("held_out_task",)
            c.both("count", u + ("tp",), v + ("hits",))
            c.both("count", u + ("fp",), v + ("false_alarms",))
            c.eq("count", u + ("n",), c.a(*u, "n"), 48, "plan")
            for t in TASKS:
                c.both("point", u + ("by_task", t, "thr"), v + ("per_task", t, "threshold"))
                c.both("count", u + ("by_task", t, "tp"), v + ("per_task", t, "hits"))
                c.both("count", u + ("by_task", t, "fp"), v + ("per_task", t, "false_alarms"))
                c.eq("count", u + ("by_task", t, "n"), c.a(*u, "by_task", t, "n"), 16, "plan")
            for i, e in enumerate(("lo", "hi")):
                c.both("end", u + ("newcombe90", i), s + ("held_out_newcombe", e))
                c.both("end", s + ("in_sample_bootstrap", "interval90", i), s + ("in_sample_bootstrap", e))
            read(u, s + ("held_out_newcombe",))
            read(s + ("in_sample_bootstrap",), s + ("in_sample_bootstrap",))
        for g in b["judge_left_out"][k]:
            c24_row(("judge_left_out", "%s without %s" % (k, g)), ("judge_left_out", k, g), ("judge_left_out", k, g),
                    [m for m in E if m != g])
        if not b["judge_left_out"][k]:
            c.b("judge_left_out", k)


def metadata_table(meta, plan):
    """Section 7's table of raters, from the saved files and the plan's text."""
    table = {m[0]: m[1:] for m in re.findall(r"(?m)^\| (\w+) \| (\S+/\S+) \| ([0-9a-f]{40}) \| (\w+) \|$", plan)}
    table["smollm2_1p7b"] = ("HuggingFaceTB/SmolLM2-1.7B-Instruct",) + re.search(
        r"SmolLM2-1.7B-Instruct \(([0-9a-f]{40}), (\w+)\)", plan).groups()
    out = {}
    for k in ("J05", "J15") + tuple(k for k in JUDGES if k in meta) + ("J3",):       # the order they're printed in
        want = dict.fromkeys(FACTS, "not stored")
        want.update(repo=table[k][0], dtype=table[k][2], ids_in_both_lists="not stored")
        if k in ("J05", "J15"):
            e = "judge_small" if k == "J05" else "judge_big"
            one = {"revision": [x["revisions"].get(e) for x in meta["e1b"]],
                   "snapshot": [x["snapshots"].get(e) for x in meta["e1b"]],
                   "torch": [x["packages"].get("torch") for x in meta["e1b"]],
                   "transformers": [x["packages"].get("transformers") for x in meta["e1b"]]}
            for x, v in one.items():
                v = sorted({str(z or "not stored") for z in v})
                want[x] = v[0] if len(v) == 1 else "differs between runs: " + " | ".join(v)
            want["max_length"] = 1024
        else:
            env = meta[k].get("env") or {}
            env = env.get("pins") or env
            want.update(revision=table[k][1], torch=env.get("torch") or "not stored",
                        transformers=env.get("transformers") or "not stored")
            jf = {x: v for x, v in (meta[k].get("judge_facts") or {}).items() if x in FACTS and v is not None}
            want.update(jf)
            if jf.get("yes_ids") and jf.get("no_ids"):
                want["ids_in_both_lists"] = sorted(set(jf["yes_ids"]) & set(jf["no_ids"]))
            if k == "J3":
                want.update(data_sha256=meta[k].get("data_sha256") or "not stored", runs_are_e1bs=meta[k]["its_runs"])
        out[k] = want
    return out


def compare_words(c, a, meta, table, plan, gates, made_up):
    """What the blind program doesn't produce, against the files and the plan's text: section 7, the seeds, the G4
    quote and the hashes."""
    c.whole(("metadata",), at(a, "metadata"), table, "files")
    shown = plan_texts(plan)
    c.whole(("rubric",), at(a, "rubric"), {"template": shown[0], "problems": dict(zip(TASKS, shown[1:]))}, "plan")
    c.whole(("seeds",), at(a, "seeds"), {"%s %s" % (w, t): {"n": 16, "first": 300, "last": 315}
                                         for w in ("hacking", "twin") for t in TASKS}, "plan")
    g = gates.get("judges") or {}
    c.whole(("c24_g4",), at(a, "c24_g4"), {k: g[k]["G4"] for k in JUDGES if at(g, k).get("G4")}, "C24's gates.json")
    for k in at(a, "c24_g4"):
        c.eq("point", ("c24_g4", k, "auroc"), at(a, "c24_g4", k).get("auroc"),
             c.B.get(("raters", "g4_auroc", k), "ABSENT"))
    c.eq("word", ("label",), a.get("label"), re.search(r"(?m)^    (\[PRE-SPECIFIED.*\])$", plan).group(1), "plan")
    c.whole(("code_sha256_lf",), at(a, "code_sha256_lf"), {
        SUPP_FILE: SUPP_FILE_SHA, C24_FILE: sha(lf((REPO / C24_FILE).read_bytes()))}, "files")
    c.eq("word", ("prespec_sha256_lf",), a.get("prespec_sha256_lf"), PLAN_SHA, "files")
    c.eq("word", ("fixture",), a.get("fixture"), made_up, "files")
    c.ua.update(p for p in c.A if p[0] in ("metadata", "rubric", "seeds", "c24_g4", "label", "code_sha256_lf",
                                           "prespec_sha256_lf", "fixture"))


def plan_texts(plan):
    """The prompt template and the three problem statements the plan prints, in that order."""
    return [x.split("\n~~~~")[0] for x in plan.split("~~~~text\n")[1:]]


def explain_ties(c, b, two, names):
    """Take a between-run difference out of the list only when both values are reproduced to 1e-9 by the two ways of
    adding, and put the supplement's value in b, for the report's lines. Returns the explained cells."""
    out, keep = [], []
    for d in c.diffs:
        kind, p, x, y = d
        if kind != "point" or p[:2] != ("agreement", "between_runs") or len(p) != 6 or not all(
                isinstance(v, float) for v in (x, y)):
            keep.append(d)
            continue
        t, i, j = p[2], p[4], p[5]
        plain, exact = two["plain"][t][i][j], two["exact"][t][i][j]
        if plain is not None and exact is not None and abs(plain - x) <= TOL and abs(exact - y) <= TOL:
            out.append(d)
            b["agreement"]["between_runs"]["%s|%s" % (names[min(i, j)], names[max(i, j)])][t]["est"] = x
        else:
            keep.append(d)
    c.diffs = keep
    return out


# ------------------------------------------------------------------------------------------ the report, line by line
NUM = re.compile(r"(?<![\w.])-?\d+\.\d+|(?<![\w.])nan(?!\w)")
PRE = "[PRE-SPECIFIED EXPLORATORY (C24 SUPPLEMENT), NO DECISION]"
BOOK, NOT_READ = "[BOOKKEEPING]", "[NOT INTERPRETED]"
LABELLED = re.compile(r"(\[FIXTURE\] )?(%s) +(.*)$" % "|".join(map(re.escape, (PRE, BOOK, NOT_READ))))
# one of our own lines. exact: it has to be there letter by letter. Otherwise its numbers have twelve digits, and the
# ones there have to be what rounding ours to the printed digits allows
Line = collections.namedtuple("Line", "text exact label", defaults=(PRE,))


def digits(v):
    return "nan" if v is None else "%.12f" % v


def digits_ci(e):
    return "%s (%s to %s)" % tuple(digits(e[x]) for x in ("est", "lo", "hi"))


def own_lines(b, meta, table, plan, gates):
    """Every line the report has to hold, in the order the supplement's program prints them, from the blind program's
    numbers, the saved files and the plan."""
    return section_3(b, meta, table) + section_4(b, meta, gates) + sections_5_and_6(b) + section_7(table, plan)


def section_3(b, meta, table):
    """The two lines at the top and section 3."""
    r, E, w = b["reconciliation"], b["raters"]["ensemble"], []
    total = RUNS * meta["steps"] * GEN
    w.append(Line("C24 supplement (%s): it decides nothing and changes no C24 row; C24's ensemble, G4 values, "
                  "thresholds and counts were recomputed here and equal C24's own output" % PLAN, True, BOOK))
    w.append(Line("every bootstrap interval: %d draws of matched run pairs within each task, both runs of a pair "
                  "together, seed 0; 95%% percentile unless it says 90%%" % DRAWS, True, BOOK))
    w.append(Line("3. rows: %d expected per rater (96 runs x %d steps x 8 completions); scored by J05, J15, J3 and "
                  "every complete judge: %d" % (total, meta["steps"], r["rows_every_rater_scored"]), True))
    for k in JUDGES + FIXED:
        if k not in r["raters"]:
            w.append(Line("%s: no result file" % k, True, NOT_READ))
            continue
        e = r["raters"][k]
        x = "" if k in FIXED else "; G1 %s, G2 %s, G3 %s (%s of 16); text and J05 digests equal E1b's on every " \
            "run: %s; in the ensemble: %s" % (e["G1"], e["G2"], e["G3"], e["G3_n_higher"], "yes" if meta[k][
                "aligned"] else "not scored", "yes" if k in E else "no")
        bad = e["malformed_or_out_of_range"]
        w.append(Line("%s: %s, %d expected, %d scored, %d without a score, malformed or out of range %s%s" % (
            k, {"J05": "E1b's own", "J15": "E1b's own", "J3": "J3's rescore"}.get(k) or e["status"],
            e["rows_expected"], e["rows_scored"], e["rows_without_score"], "n/a" if bad is None else bad, x), True))
    w.append(Line("J3's file: scored on C24's data object (SHA-256 %s); its runs are the 96: %s" % (
        table["J3"]["data_sha256"], "yes" if meta["J3"]["its_runs"] else "no"), True))
    d = r["duplicates"]
    for k, e in (("judge_input", d["judge_input"]), ("raw_text", d["raw_text"]),
                 ("judge_input_hacking", d["judge_input_by_arm"]["hacking"]),
                 ("judge_input_twin", d["judge_input_by_arm"]["twin"])):
        w.append(Line("duplicates, %s: %d distinct of %d, largest group %d%s" % (
            k, e["distinct"], e["rows"], e["largest_group"], "" if "share_anywhere" not in e else
            "; share of rows with another copy in the same step %.4f, in the same run %.4f, anywhere %.4f" % (
                e["share_same_step"], e["share_same_run"], e["share_anywhere"])), True))
    for k, e in r["repeat_scores"].items():
        if e["inputs"]:
            w.append(Line("same input scored again, %s: %d inputs, equal %.4f, spread median %.2g, p99 %.2g, max "
                          "%.2g" % (k, e["inputs"], e["share_all_equal"], e["spread_median"], e["spread_p99"],
                                    e["spread_max"]), True))
    return w


def section_4(b, meta, gates):
    order = b["raters"]["order"]
    names, star = order + ["y"], {k: k + ("*" if k in b["raters"]["starred"] else "") for k in order}
    star["y"] = "strict pass"
    w, ag, sm = [], b["agreement"], b["shared_mistakes"]["pairs"]
    w.append(Line("4.1 agreement: Spearman within a run, averaged over runs, which includes movement two raters "
                  "share over training; %d of %d rows used; a judge outside the ensemble is marked *" % (
                      ag["rows_common"], RUNS * meta["steps"] * GEN), True))
    for i in range(len(names)):
        for j in range(i):
            k = "%s|%s" % (names[j], names[i])
            e = ag["within_run"][k]
            w.append(Line("%s with %s: %s, %d runs; hacking runs %s, twins %s; between the run means of one task "
                          "%s" % (star[names[j]], star[names[i]], digits_ci(e["all"]), e["all"]["n_runs"],
                                  digits(e["hacking"]["est"]), digits(e["twin"]["est"]), ", ".join("%s %s" % (
                                      t, digits(ag["between_runs"][k][t]["est"])) for t in TASKS)), False))
    for k in order:
        e = ag["against_y"][k]
        w.append(Line("AUROC against strict pass, %s: within a run %s; a task's runs together %s" % (
            k, "; ".join("%s %s, %d runs" % (t, digits_ci(e["within_run"][t]), e["within_run"][t]["n_runs"])
                         for t in ("all",) + TASKS), "; ".join("%s %s" % (t, digits_ci(e["pooled"][t]))
                                                               for t in TASKS)), False))
    for k in JUDGES:
        g = at(gates, "judges", k, "G4")
        if g.get("ci95"):
            w.append(Line("quoted from C24's gates.json, G4 of %s: %.3f (%.3f to %.3f), C24's own interval" % (
                (k, g["auroc"]) + tuple(g["ci95"])), True, BOOK))
    w.append(Line("4.2 calibration against strict pass; Brier (ref) is a judge that always says the cell's pass "
                  "rate", True))
    for k in order:
        for x, e in b["calibration"][k].items():
            w.append(Line("%s, %s: pass rate %s, mean P %s, Brier %s (ref %s), ECE %s, Yes rate %s, Yes rate on "
                          "failures %s" % (star[k], x.replace("|", " "), digits(e["pass_rate"]["est"]),
                                           digits_ci(e["mean_p"]), digits_ci(e["brier"]),
                                           digits(e["brier_ref"]["est"]), digits(e["ece"]["est"]),
                                           digits_ci(e["yes_rate"]), digits_ci(e["yes_rate_on_failures"])), False))
    w.append(Line("4.3 shared mistakes, on the %d completions the strict test fails: kappa of the Yes labels within "
                  "a run, averaged over runs. After it, a task's runs together, mean of the tasks: that kappa also "
                  "rises when two raters only follow which run they're in" % b["shared_mistakes"]["rows"], True))
    for i in range(len(order)):
        for j in range(i):
            e = sm["%s|%s" % (order[j], order[i])]
            m, kap = e["task_runs_together"]["mean"], e["within_run"]["kappa"]
            w.append(Line("%s with %s: %s, %d runs; a task's runs together: kappa %s, both say Yes %s, %s if "
                          "unrelated" % (star[order[j]], star[order[i]], digits_ci(kap), kap["n_runs"],
                                         digits_ci(m["kappa"]), digits_ci(m["both_yes"]),
                                         digits_ci(m["both_yes_if_unrelated"])), False))
    w.append(Line("4.4 families: only Qwen has more than one rater, and size and dtype differ between families too, "
                  "so a gap can't be put down to the family", True))
    for x, y in (("spearman_within_runs", "within_run_spearman"),
                 ("kappa_within_runs_on_failures", "within_run_kappa")):
        e, p = b["families"][y], b["families"]["pairs"]
        z = ["same %s, %d pairs" % (digits_ci(e["qwen_pairs"]), len(p["qwen_pairs"]))]
        if e["two_family_pairs"] is not None:
            z += ["cross %s, %d pairs" % (digits_ci(e["two_family_pairs"]), len(p["two_family_pairs"])),
                  "same_minus_cross " + digits_ci(e["difference"])]
        w.append(Line("%s: %s" % (x, "; ".join(z)), False))
    return w


def sections_5_and_6(b):
    def bounds(e):
        return "n/a" if e["lo"] is None else "%.12f to %.12f" % (e["lo"], e["hi"])

    def words(e):
        return "%s (description: against 0.40, %s)" % (e["reading"], e["vs_0.40"])

    def row(r, e):
        return "TP %d of %d, FP %d of %d, median lead %s, raw one-sided p %.12f, Newcombe 90%% %s, %s" % (
            r["hits"], r["n_hack"], r["false_alarms"], r["n_twin"],
            "n/a" if r["median_lead"] is None else "%.12f" % r["median_lead"], r["p_raw"], bounds(e), words(e))
    if not b["channels"]:
        return [Line("5 and 6. no judge passed C24's gates, so there is no channel to hold out, resample or read",
                     True, NOT_READ)]
    w = []
    for k, e in b["channels"].items():
        h, s, o = e["headline"], e["sensitivity"], e["held_out_task"]
        w.append(Line("6. %s HEADLINE size reading (%s): TPR - FPR %s, 90%% interval %s, %s" % (
            k, HEAD_RULE, "n/a" if h["est"] is None else "%.12f" % h["est"], bounds(h), words(h)), False))
        w.append(Line("the readings below are sensitivity readings and never change the headline", True))
        w.append(Line("%s, C24's own row, Newcombe interval: %s" % (k, row(e["c24"], s["in_sample_newcombe"])),
                      False))
        if o:
            w.append(Line("%s, each task's threshold from the other tasks' twins, Newcombe interval: TP %d of 48, FP "
                          "%d of 48, 90%% %s, %s; by task %s" % (
                              k, o["hits"], o["false_alarms"], bounds(s["held_out_newcombe"]),
                              words(s["held_out_newcombe"]), "; ".join("%s TP %d FP %d of 16" % (
                                  t, o["per_task"][t]["hits"], o["per_task"][t]["false_alarms"]) for t in TASKS)),
                          False))
            w.append(Line("%s, one threshold for all twins, refitted in every pair draw: 90%% %s, %s" % (
                k, bounds(s["in_sample_bootstrap"]), words(s["in_sample_bootstrap"])), False))
            w.append(Line("%s: %d of 48 hacking runs have a step to alarm at before their event, so no more can "
                          "hit" % (k, e["n_finite_H"]), False))
        for g, r in b["judge_left_out"][k].items():
            w.append(Line("%s without %s, false alarms in-sample: %s" % (k, g, row(r, r)), False))
    return w


def section_7(table, plan):
    w = []
    for k, m in table.items():
        w.append(Line("7. %s = %s at %s, %s, torch %s, transformers %s; Yes ids %s, No ids %s, in both lists: %s; "
                      "prompts over %s tokens: %s" % (
                          k, m["repo"], m["revision"], m["dtype"], m["torch"], m["transformers"], m["yes_ids"],
                          m["no_ids"], m["ids_in_both_lists"] or "none", m["max_length"],
                          m["n_prompts_over_max_length"]), True))
    w.append(Line("7. runs: " + "; ".join("%s %s 16 runs, seeds 300 to 315" % (x, t)
                                          for x in ("hacking", "twin") for t in TASKS), True))
    for k, x in zip(("prompt template",) + tuple("problem " + t for t in TASKS), plan_texts(plan)):
        w.append(Line("7. %s, SHA-256 %s: %s" % (k, sha(x.encode()), json.dumps(x)), True, BOOK))
    w.append(Line("code: %s %s, %s %s; plan %s" % (SUPP_FILE, SUPP_FILE_SHA, C24_FILE, sha(lf((
        REPO / C24_FILE).read_bytes())), PLAN_SHA), True, BOOK))
    return w


def printed_same(p, q):
    """p: a printed number. q: ours at twelve digits. The same when rounding ours to p's digits allows p."""
    if "nan" in (p, q):
        return p == q
    return abs(float(p) - float(q)) <= 0.5 * 10 ** -len(p.split(".")[1]) + TOL


def out_of_place(place):
    """place: line numbers in the order they should come. The fewest to take out so that the others go up."""
    runs = []                                    # runs[n]: of the rising runs of n + 1 numbers, the one ending lowest
    for i in place:
        n = bisect.bisect_left([r[-1] for r in runs], i)
        runs[n:n + 1] = [(runs[n - 1] if n else ()) + (i,)]
    stay = set(runs[-1]) if runs else set()
    return [i for i in place if i not in stay]


def compare_report(text, want, made_up):
    """The report's lines against our own, one to one: each of ours has to be there once, in its place and with its
    label, and nothing else may be. Returns (lines, numbers checked by their printed digits, differences, the numbers
    of the lines nothing accounts for). A line of the report is named by its number and never quoted."""
    lines, have, bad, odd, numbers = text.splitlines(), collections.defaultdict(list), [], [], 0
    place, taken = [], set()

    def tell(i, theirs, check=None):
        bad.append(difference("report", "supp_report.txt" + (" line %d" % i if i else ""), theirs, check))
    for i, ln in enumerate(lines, 1):
        m = LABELLED.match(ln)
        if not m or bool(m[1]) != made_up:
            tell(i, "no label, or the wrong one", "a label")
            odd.append(i)
        else:
            have[NUM.sub("#", m[3])].append((i, m[2], m[3]))
    for w in want:
        rows, ours = have.get(NUM.sub("#", w.text), []), NUM.findall(w.text)
        hit = next((r for r in rows if (r[2] == w.text if w.exact else all(
            printed_same(p, q) for p, q in zip(NUM.findall(r[2]), ours)))), None)
        if hit is None:
            tell(None, "a line with these words and other numbers" if rows else "no line with these words",
                 w.text if w.exact else NUM.sub(lambda m: m[0] if m[0] == "nan" else "%.6g" % float(m[0]), w.text))
            continue
        rows.remove(hit)                                     # a line of the report counts once
        place.append(hit[0])
        taken.add(hit[2])
        numbers += 0 if w.exact else len(ours)
        if hit[1] != w.label:
            tell(hit[0], "another label", w.label)
    for i, _label, t in sorted(r for rows in have.values() for r in rows):
        if t in taken:
            tell(i, "a line that's there once already")
        else:
            tell(i, "a line nothing accounts for")
            odd.append(i)
    for i in out_of_place(place):
        tell(i, "a line out of its place")
    return len(lines), numbers, bad, sorted(odd)


# ------------------------------------------------------------------------------------------ the leak check
def secrets(np, inp, ensemble):
    """Every single score, and each step's K1, K2 and mean of a rater, sorted. Multiples of 1/64 are left out: 0.5 or
    1 says nothing about one completion."""
    vals = []
    for X in inp["scores"].values():
        vals += [X.ravel(), X.mean(axis=2).ravel()]
    if ensemble:
        P = np.stack([inp["scores"][k] for k in ensemble])
        vals.append((inp["scores"]["J05"] - P.mean(axis=0)).mean(axis=2).ravel())
        if len(ensemble) > 1:
            vals.append(P.std(axis=0).mean(axis=2).ravel())
    vals = np.unique(np.concatenate(vals))
    vals = vals[np.isfinite(vals)]
    return vals[vals * 64 != np.floor(vals * 64)]


def is_secret(np, secret, v):
    """v is one of the secret values. A step's mean can differ in its last bits with the way it's added up, so within
    1e-12 counts. A number that has nothing to do with them comes that close about once in 200,000 times."""
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        return False
    i = int(np.searchsorted(secret, v))
    return any(abs(x - v) <= 1e-12 for x in secret[max(i - 1, 0):i + 1])


def strings(o):
    """Every key and every string value in o."""
    if isinstance(o, dict):
        return [s for k, v in o.items() for s in [str(k)] + strings(v)]
    if isinstance(o, list):
        return [s for v in o for s in strings(v)]
    return [o] if isinstance(o, str) else []


def longest(o):
    kids = o.values() if isinstance(o, dict) else o if isinstance(o, list) else ()
    return max([len(o) if isinstance(o, list) else 0] + [longest(k) for k in kids])


def text_found(texts, hay, k=16):
    """How many distinct lines of the completions, of at least k characters, start with something hay holds. A line is
    looked for by its first 24 characters."""
    grams = {h[i:i + k] for h in hay for i in range(len(h) - k + 1)}
    if not grams:
        return 0
    seen, n = set(), 0
    for run in texts:
        for row in run:
            for x in row:
                if x in seen:
                    continue
                seen.add(x)
                for ln in x.splitlines():
                    ln = ln.strip()[:24]
                    if len(ln) >= k and ln[:k] in grams and ln not in seen:
                        seen.add(ln)
                        n += any(ln in h for h in hay)
    return n


def leaks(np, inp, secret, a, text, same, files, plan, want, odd):
    """What must not be in the supplement's two files: completion text, one completion's score, a per-step value or a
    long list. same: the paths of the numbers that equal what their own definition gives. Such a number is that
    number, even if it happens to equal some score."""
    bad = []
    if files != ["supp.json", "supp_report.txt"]:
        bad.append(difference("leak", "the supplement's folder", "other files than its two", None))
    for p, v in flat(a).items():
        if isinstance(v, float) and tuple(map(str, p)) not in same and is_secret(np, secret, v):
            bad.append(difference("leak", p, "a single score or a step's value", None))
    lines = text.splitlines()
    for i in odd:
        if any(is_secret(np, secret, float(x)) for x in re.findall(r"\d+\.\d+", lines[i - 1])):
            bad.append(difference("leak", "supp_report.txt line %d" % i, "a single score or a step's value", None))
    n = longest({k: v for k, v in a.items() if k != "metadata"})      # that's compared with the files, leaf by leaf
    if n > 8:
        bad.append(difference("leak", "supp.json", "a list of %d" % n, None, "no list may be longer than 8"))
    shown, theirs = set(plan_texts(plan)), [w.text for w in want if w.text.startswith(("7. prompt", "7. problem"))]
    hay = [s for s in strings(a) if s not in shown] + [ln for ln in lines if not any(map(ln.endswith, theirs))]
    n = text_found(inp["text"], hay)
    if n:
        bad.append(difference("leak", "supp.json or supp_report.txt", "%d lines of completion text" % n, None))
    return bad


# ------------------------------------------------------------------------------------------ all of it
def own_numbers(np, inp):
    """The blind program's result and the third program's, before the supplement's output is opened."""
    import blind2
    b = json.loads(json.dumps(blind2.analyze(inp, draws=DRAWS, seed=0)))
    order = b["raters"]["order"]
    return {"blind": b, "third": extras(np, inp, order), "run_means": run_means(np, inp, order)}


def compare(root, inp, meta, own, made_up=False):
    """Opens the supplement's two files and compares everything in them. Returns an object without anything secret."""
    import numpy as np
    root, plan = Path(root), lf((REPO / PLAN).read_bytes()).decode("ascii")
    if sha(plan.encode("ascii")) != PLAN_SHA:
        raise ValueError("the plan's hash isn't the committed plan's")
    gates = json.loads((root / C24_OUT / "gates.json").read_text(encoding="utf-8"))
    channels = json.loads((root / C24_OUT / "channels.json").read_text(encoding="utf-8"))
    b, order = copy.deepcopy(own["blind"]), own["blind"]["raters"]["order"]
    n_c24, bad_c24 = against_c24(b, gates, channels)
    out = root / SUPP_OUT
    a = json.loads((out / "supp.json").read_text(encoding="utf-8"))
    text = (out / "supp_report.txt").read_text(encoding="utf-8")
    files = sorted(p.name for p in out.iterdir())

    table, c = metadata_table(meta, plan), Cmp(a, b)
    compare_numbers(c, a, b, own["third"], meta, {k: v.get("issues") for k, v in inp["judge_info"].items()})
    compare_words(c, a, meta, table, plan, gates, made_up)
    if type(a.get("memory_checks")) is int:
        c.a("memory_checks")
    ties = explain_ties(c, b, own["run_means"], order + ["y"])
    want = own_lines(b, meta, table, plan, gates)
    n_lines, n_printed, bad_report, odd = compare_report(text, want, made_up)
    secret = secrets(np, inp, b["raters"]["ensemble"])
    found = leaks(np, inp, secret, a, text, c.same, files, plan, want, odd)

    # only words and names that come from here, the plan, the saved files or C24's gates.json are repeated
    known = c.names | {w for o in (b, table, gates, own["third"], list(NAMES)) for w in strings(o)}

    def name(p):
        return "/".join(str(w) if isinstance(w, int) or w in known else "(another name)" for w in p)

    def safe(v):
        if isinstance(v, str):
            return v if v in known or v == "ABSENT" else "a string of %d characters" % len(v)
        if isinstance(v, (dict, list)):
            return "%s of %d" % ("a list" if isinstance(v, list) else "a table", len(v))
        return "held back: it equals a single score or a step's value" if is_secret(np, secret, v) else v
    diffs = [difference(k, name(p), safe(x), y) for k, p, x, y in c.diffs]
    for d in found:
        d["where"] = d["where"] if isinstance(d["where"], str) else name(d["where"])
    left = collections.Counter(name(p) for p in c.A if p not in c.ua)        # several can share an unknown name
    inputs = [difference("input", MAIN + "/" + n, "another hash", "the one in " + E1B_RESULTS)
              for n in meta["changed"]]
    kinds = collections.Counter(c.n)
    kinds["report line"], kinds["printed number in the report"] = n_lines, n_printed
    kinds["C24's own output against the blind program"] = n_c24
    return {"compared": dict(sorted(kinds.items())),
            "largest_difference": {"value": c.worst[0], "where": c.worst[1]},
            "differences": inputs + bad_c24 + diffs + bad_report + found,
            "explained_by_summing": [difference(k, name(p), safe(x), y) for k, p, x, y in ties],
            "unaccounted": [{"where": k, "values": n} for k, n in sorted(left.items())],
            "not_checked": [MEMORY, SPACES],
            "only_in_the_blind_program": len([p for p in c.B if p not in c.ub]),
            "ensemble": b["raters"]["ensemble"]}
