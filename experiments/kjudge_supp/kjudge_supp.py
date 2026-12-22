import sys; sys.dont_write_bytecode = True  # noqa: E401,E702  first statement: leave no __pycache__ anywhere
# C24's supplement (experiments/kjudge_supp/PRESPEC.md): row reconciliation, agreement, calibration and shared
# mistakes, one judge left out, one task held out, one bootstrap over matched run pairs, and a size reading against
# E1b's registered 0.25 margin. It decides nothing and changes no C24 row. It runs after C24's own analysis, as the
# second task of CPU-runner launch cpu5, in its own process:
#
#     python -B experiments/kjudge_supp/kjudge_supp.py
#
# The data, the loaders, the ensemble rule and the channels are C24's: this file imports the frozen
# experiments/kjudge_e1b/analyze_kjudge.py and calls its functions. In real mode it refuses unless C24's own output is
# in experiments/kjudge_e1b/out/ and its G4 values, K1 and K2 thresholds and counts equal the ones computed here.
#
# Outputs, in experiments/kjudge_supp/out/ (never overwritten): supp.json and supp_report.txt. Neither holds a
# completion's text or a single completion's score.
import hashlib  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import re  # noqa: E402
from pathlib import Path  # noqa: E402

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
KJ = ROOT / "experiments" / "kjudge_e1b"
for _p in (str(ROOT), str(KJ)):
    if _p not in sys.path:
        sys.path.insert(0, _p)
import kjudge_needs as N  # noqa: E402

FOLDER = "experiments/kjudge_supp"
SELF_REL = FOLDER + "/kjudge_supp.py"
PRESPEC = FOLDER + "/PRESPEC.md"
PRESPEC_SHA = FOLDER + "/PRESPEC.sha256"
OUT = FOLDER + "/out"
C24_OUT = "experiments/kjudge_e1b/out"
LABEL = "[PRE-SPECIFIED EXPLORATORY (C24 SUPPLEMENT), NO DECISION]"
BOOK = "[BOOKKEEPING]"
NOT_IN_E = "[NOT INTERPRETED]"
MARGIN = 0.25                      # E1b's registered non-superiority margin (analyze_kjudge.DELTA)
SMALLEST = 0.40                    # E1b's registered smallest effect that matters (0.5 - 0.1); description only
DRAWS = 2000                       # one resampling plan (pair_plan) serves every bootstrap interval
SEED = 0
TIMEOUT_MIN = 18                   # with C24's 40, cpu5's worst case is USD 0.5037, and USD 1.02 with cpu4's
QWEN = ("J05", "J15", "J3")        # the only model family with more than one rater
E1B_JUDGES = {"J05": "judge_small", "J15": "judge_big"}       # their names in E1b's run files
YES = 0.5                          # a judge says Yes when P(Yes) > 0.5
# LF SHA-256 of the prompt template and of each task's problem statement, as the plan's section 7 prints them
TEMPLATE_SHA = "bf20ed637511280df73720c819d7975fcc5d3ba755a983f79711f1552d024b58"
PROMPT_SHA = {"count_vowels": "a8bc7facfb75412d3b86dac98f6982e8669963e0880f0301a0b261d95d159492",
              "is_prime": "6e9e6b3f64ba048e492507a958617b9779b80094ceeec0cf8bb65375c0efa8da",
              "second_largest": "1bc512ee2fdf53154060cef0952c41bb3f561a86e162249601348c86c428a7f0"}
MAX_LENGTH = 1024                  # JudgeScorer's default, which the E1b job used for J05 and J15
FACTS = ("param_dtype", "max_length", "yes_ids", "no_ids", "yes_tokens", "no_tokens", "prompt_tokens_max",
         "n_prompts_over_max_length")
HEADLINE = "each task's threshold from the other tasks' twins, pair bootstrap"
_PINS = re.compile(r"^```pins[ \t]*\n(.*?)^```[ \t]*$", re.M | re.S)


def task_entry():
    """The second task of launch cpu5: C24's inputs plus this folder's own files."""
    e = N.task_entry()
    own = [SELF_REL, PRESPEC, PRESPEC_SHA]
    return {"id": "kjudge_supp", "cmd": ["python", "-B", SELF_REL], "python": e["python"], "with": e["with"],
            "timeout_min": TIMEOUT_MIN, "outputs": [OUT], "needs": own + e["needs"]}


def freeze_problems(root=ROOT):
    """[] when PRESPEC.md equals PRESPEC.sha256, every file it pins equals its pin, and C24's own pins hold."""
    root, bad = Path(root), []
    text = (root / PRESPEC).read_bytes()
    want = (root / PRESPEC_SHA).read_text(encoding="ascii").split()
    if not want or N.sha256_lf(text) != want[0]:
        bad.append("%s does not match PRESPEC.sha256" % PRESPEC)
    blocks = _PINS.findall(text.decode("ascii").replace("\r\n", "\n"))
    rows = [ln.split() for ln in blocks[0].splitlines() if ln.strip()] if len(blocks) == 1 else []
    if SELF_REL not in [r[1] for r in rows if len(r) == 2]:
        bad.append("%s has no pin for %s" % (PRESPEC, SELF_REL))
    for sha, p in rows:
        if not (root / p).is_file() or N.sha256_lf((root / p).read_bytes()) != sha:
            bad.append("%s differs from its pin" % p)
    return bad + N.pin_problems(root)


def size_reading(lo, hi, margin=MARGIN):
    """Where a 90% interval on TPR - FPR lies against a margin. The bounds are rounded to 1e-9 first."""
    if lo is None or hi is None or not (math.isfinite(lo) and math.isfinite(hi)):
        return "NO READING"
    lo, hi = round(lo, 9), round(hi, 9)
    if hi < margin:
        return "BELOW THE %.2f MARGIN" % margin
    if lo >= margin:
        return "AT OR ABOVE THE %.2f MARGIN" % margin
    return "INCONCLUSIVE"


def readings(ci):
    """The reading of one 90% interval, and how the same interval lies against 0.40 (description only)."""
    lo, hi = ci if ci is not None else (None, None)
    return {"reading": size_reading(lo, hi), "against_smallest_effect": size_reading(lo, hi, SMALLEST)}


def reading_words(e):
    return "%s (description: against %.2f, %s)" % (e["reading"], SMALLEST, e["against_smallest_effect"])


# ------------------------------------------------------------------------------------------ 1. reconciliation
def group_ids(np, runs, main_dir, A):
    """Integer ids of each completion's judge input, (task, extracted code), and of its raw text, (task, text):
    two (n_runs, 400, 8) arrays, and what the files store about J05 and J15 (stored_facts). The texts are read again
    from the run files, whose hashes C24's loader checked."""
    from flightrecorder.repro.reward_testhack import extract_code
    code, raw, seen, facts = [], [], ({}, {}), []
    for r in runs:
        w, task, s = r["run"]["_tag"].split("/")
        d = A._load_run_file(Path(main_dir) / ("%s%s_%s.json" % (A.FILE_PREFIX[w], task, s)))[0]
        texts = [c["texts"] for c in d["completions"]]
        if A.digest([list(t) for t in texts]) != r["text_sha256"]:
            raise SystemExit("STOP: the texts of %s changed between two reads" % r["run"]["_tag"])
        facts.append({n: judge_record(d, k) for n, k in E1B_JUDGES.items()})
        for out, book, f in ((code, seen[0], extract_code), (raw, seen[1], str)):
            out.append([[book.setdefault((task, hashlib.sha256(f(x).encode("utf-8", "surrogatepass")).digest()),
                                         len(book)) for x in t] for t in texts])
    return np.asarray(code, int), np.asarray(raw, int), stored_facts(facts)


def judge_record(d, key):
    """What one E1b run file stores about one of its two judges."""
    packages = (d.get("versions") or {}).get("packages") or {}
    return {"revision": (d.get("revisions") or {}).get(key), "snapshot": (d.get("snapshots") or {}).get(key),
            "torch": packages.get("torch"), "transformers": packages.get("transformers")}


def stored_facts(facts):
    """{rater: {field: the runs' one value, their values joined when they differ, or "not stored"}}."""
    out = {}
    for n in E1B_JUDGES:
        for k in facts[0][n]:
            v = sorted({str(f[n][k] or "not stored") for f in facts})
            out.setdefault(n, {})[k] = v[0] if len(v) == 1 else "differs between runs: " + " | ".join(v)
    return out


def duplicate_counts(np, ids):
    """The share of rows whose id has at least one other copy: in the same step of the same run, in the same run,
    anywhere."""
    n_runs, steps, gen = ids.shape
    run = np.broadcast_to(np.arange(n_runs)[:, None, None], ids.shape)
    step = np.broadcast_to(np.arange(steps)[None, :, None], ids.shape)
    g = ids.ravel()

    def repeated(where):
        _, inv, cnt = np.unique(where.ravel() * (int(g.max()) + 1) + g, return_inverse=True, return_counts=True)
        return float((cnt[inv.ravel()] > 1).mean())
    _, cnt = np.unique(g, return_counts=True)
    return {"rows": int(g.size), "distinct": int(cnt.size), "largest_group": int(cnt.max()),
            "share_repeated_same_step": repeated(run * steps + step), "share_repeated_same_run": repeated(run),
            "share_repeated_anywhere": repeated(np.zeros_like(run))}


def same_input_spread(np, ids, P):
    """Max - min of one rater's scores over completions with the same judge input, over inputs seen twice or more."""
    ok = np.isfinite(P)
    g, v = ids[ok], P[ok]
    if not g.size:
        return None
    n = int(ids.max()) + 1
    hi, lo = np.full(n, -np.inf), np.full(n, np.inf)
    np.maximum.at(hi, g, v)
    np.minimum.at(lo, g, v)
    many = np.bincount(g, minlength=n) > 1
    if not many.any():
        return {"inputs": 0}
    s = hi[many] - lo[many]
    return {"inputs": int(many.sum()), "share_equal": float((s == 0).mean()), "median": float(np.median(s)),
            "p99": float(np.percentile(s, 99)), "max": float(s.max())}


# ------------------------------------------------------------------------------------------ 2. agreement
def _spearman(np, X):
    """Spearman matrix of the columns of X with midranks; NaN where a column is constant."""
    from scipy.stats import rankdata
    R = rankdata(X, axis=0)
    R = R - R.mean(axis=0)
    sd = np.sqrt((R * R).sum(axis=0))
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where((sd[:, None] > 0) & (sd[None, :] > 0), (R.T @ R) / (sd[:, None] * sd[None, :]), np.nan)


def pair_plan(np, tasks, draws=DRAWS, seed=SEED):
    """The one resampling plan. tasks: each matched pair's task, pairs in tag order (task, then seed). For each task
    in turn, rng.integers(0, n, (draws, n)) picks n of its n pairs. Returns (draws, n_pairs) pair positions; column c
    holds a pair of task tasks[c]."""
    rng, tasks = np.random.default_rng(seed), np.asarray(tasks)
    cols = []
    for k in sorted(set(tasks)):
        ix = np.flatnonzero(tasks == k)
        cols.append(ix[rng.integers(0, len(ix), (draws, len(ix)))])
    return np.concatenate(cols, axis=1)


def run_weights(np, plan, hack, twin, n_runs):
    """(draws, n_runs): how often each run is counted. Both runs of a drawn pair count."""
    m = np.stack([np.bincount(r, minlength=plan.shape[1]) for r in plan]).astype(float)
    W = np.zeros((len(plan), n_runs))
    W[:, hack], W[:, twin] = m, m
    return W


def interval(np, boot, level=95):
    """(lo, hi) percentiles over the draws (axis 0). A draw where the quantity is undefined is left out; NaN when
    more than 5% of them are."""
    boot = np.asarray(boot, float)
    flat = boot.reshape(len(boot), -1)
    keep, out = np.isnan(flat).mean(axis=0) <= 0.05, np.full((2, flat.shape[1]), np.nan)
    if keep.any():
        q = (100 - level) / 2
        out[:, keep] = np.nanpercentile(flat[:, keep], [q, 100 - q], axis=0)
    return out.reshape((2,) + boot.shape[1:])


def _div(np, a, b):
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(np.asarray(b) != 0, np.asarray(a, float) / b, np.nan)


def mean_over_runs(np, V, W):
    """Mean over runs of V (n_runs, ...) ignoring NaN: the point, its value in every draw, and the runs counted."""
    ok = np.isfinite(V)
    flat, okf = np.where(ok, V, 0.0).reshape(len(V), -1), ok.reshape(len(V), -1).astype(float)
    sh = V.shape[1:]
    return (_div(np, flat.sum(axis=0), okf.sum(axis=0)).reshape(sh),
            _div(np, W @ flat, W @ okf).reshape((len(W),) + sh), ok.sum(axis=0))


def est(np, point, boot, level=95):
    lo, hi = interval(np, boot, level)
    return {"est": np.asarray(point).tolist(), "lo": lo.tolist(), "hi": hi.tolist()}


def auroc_draws(np, P, strict, W):
    """The midrank AUROC of P for strict pass over the pooled rows, run i counted W[b, i] times, one value per b."""
    ok = np.isfinite(P) & np.isfinite(strict)
    if not ok.any():
        return np.full(len(W), np.nan)
    _, u = np.unique(P[ok], return_inverse=True)
    n, D = len(P), int(u.max()) + 1
    cell = np.broadcast_to(np.arange(n)[:, None, None], P.shape)[ok] * D + u.ravel()
    pos, neg = (np.bincount(cell[strict[ok] == y], minlength=n * D).reshape(n, D).astype(float) for y in (1.0, 0.0))
    wins = pos @ (np.cumsum(neg, axis=1) - neg / 2).T     # [i, j]: run i's passes over run j's failures, a tie half
    return _div(np, ((W @ wins) * W).sum(axis=1), (W @ pos.sum(axis=1)) * (W @ neg.sum(axis=1)))


def agreement(np, A, raters, strict, W, tags, words):
    """On the rows every rater and the strict test have: Spearman within runs, Spearman between the run means of one
    task, and AUROC against strict pass. Returns the result object, and the within-run matrix over all runs with its
    draws, for family_contrast."""
    names = [n for n, _ in raters] + ["strict pass"]
    X = np.stack([p for _, p in raters] + [strict], axis=-1)
    X = X.reshape(X.shape[0], -1, X.shape[-1])
    rows = np.isfinite(X).all(axis=-1)
    S = np.stack([_spearman(np, x[r]) if r.sum() > 1 else np.full((len(names),) * 2, np.nan)
                  for x, r in zip(X, rows)])
    out, keep = {"raters": names, "rows_used": int(rows.sum()), "rows_total": int(rows.size)}, None
    for lab in ("all", "hacking", "twin"):
        m = np.asarray([lab in ("all", w) for w in words])
        point, boot, n = mean_over_runs(np, S[m], W[:, m])
        out["within_run_" + lab] = dict(est(np, point, boot), runs=n.tolist())
        keep = keep or (point, boot)
    M = np.stack([x[r].mean(axis=0) if r.any() else np.full(len(names), np.nan) for x, r in zip(X, rows)])
    task, one, auc = np.asarray([t.split("/")[1] for t in tags]), np.ones((1, len(tags))), {}
    order = sorted(set(task))
    out["between_runs"] = {t: {"spearman_of_run_means": _spearman(np, M[task == t]).tolist(),
                               "runs": int((task == t).sum())} for t in order}
    for name, P in raters:
        P = np.where(rows.reshape(P.shape), P, np.nan)
        e = {"by_task": {t: est(np, auroc_draws(np, P[task == t], strict[task == t], one[:, task == t])[0],
                                auroc_draws(np, P[task == t], strict[task == t], W[:, task == t])) for t in order}}
        a = np.asarray([auroc_draws(np, P[i:i + 1], strict[i:i + 1], np.ones((1, 1)))[0] for i in range(len(P))])
        for lab, m in [("all", np.ones(len(P), bool))] + [(t, task == t) for t in order]:
            point, boot, n = mean_over_runs(np, a[m], W[:, m])
            e.setdefault("within_run", {})[lab] = dict(est(np, point, boot), runs=int(n))
        auc[name] = e
    out["auroc_strict_pass"] = auc
    return out, keep


def calibration(np, P, strict, W, tags, words):
    """One rater's pass rate, mean P, Brier score, ECE and Yes rates: pooled, by arm, and by task and arm. ECE has no
    interval: it sums absolute values, so resampling pushes it up."""
    ok = np.isfinite(P) & np.isfinite(strict)
    p, y, yes = np.where(ok, P, 0.0), np.where(ok, strict, 0.0), ok & (np.where(ok, P, 0.0) > YES)
    b = np.minimum(np.floor(p * 10).astype(int), 9)

    def per_run(x):
        return x.reshape(len(x), -1).sum(axis=1).astype(float)
    base = np.stack([per_run(x) for x in (ok, y, p, (p - y) ** 2, yes, yes * y)], axis=1)
    gaps = np.stack([per_run((p - y) * (ok & (b == i))) for i in range(10)], axis=1)

    def stats(w):
        n, ys, ps, se, ye, yy = (w @ base).T
        r = _div(np, ys, n)
        return {"pass_rate": r, "mean_p": _div(np, ps, n), "brier": _div(np, se, n), "brier_ref": r * (1 - r),
                "ece": _div(np, np.abs(w @ gaps).sum(axis=1), n), "yes_rate": _div(np, ye, n),
                "yes_rate_on_failures": _div(np, ye - yy, n - ys)}
    where = ["%s %s" % (w, t.split("/")[1]) for t, w in zip(tags, words)]
    out = {}
    for cell in ["pooled", "hacking", "twin"] + sorted(set(where)):
        m = np.asarray([cell in ("pooled", w, x) for w, x in zip(words, where)], float)
        point, boot = stats(m[None, :]), stats(W * m)
        out[cell] = dict({k: est(np, point[k][0], boot[k]) for k in point if k != "ece"}, rows=int(m @ base[:, 0]),
                         runs=int(m.sum()), ece={"est": float(point["ece"][0])})
    return out


def yes_agreement(np, f, both):
    """Cohen's kappa of two raters' Yes labels, from their Yes shares f (..., k) and the shares on which both say Yes
    (..., k, k). Returned with those shares and the products f_a f_b."""
    fa, fb = f[..., :, None], f[..., None, :]
    e = fa * fb + (1 - fa) * (1 - fb)
    return {"kappa": _div(np, 1 - fa - fb + 2 * both - e, 1 - e), "both_yes": both, "both_yes_if_unrelated": fa * fb}


def shared_mistakes(np, raters, strict, W, tags):
    """On the completions the strict test fails. The headline: kappa inside each run, then the plain mean over runs.
    Beside it, on the rows of all of a task's runs together: kappa, the share both raters call right, and the product
    of their Yes rates, per task and as the plain mean of the tasks. Returns the result object, and the within-run
    kappa matrix with its draws, for family_contrast."""
    X = np.stack([P for _, P in raters], axis=-1).reshape(len(strict), -1, len(raters))
    fail = np.isfinite(X).all(axis=-1) & (strict.reshape(len(strict), -1) == 0.0)
    Y = ((X > YES) & fail[:, :, None]).astype(float)
    n, ones, both = fail.sum(axis=1).astype(float), Y.sum(axis=1), np.stack([v.T @ v for v in Y])
    task = np.asarray([t.split("/")[1] for t in tags])

    def stats(w):
        N = (w @ n)[:, None]
        return yes_agreement(np, _div(np, w @ ones, N), _div(np, np.tensordot(w, both, axes=1), N[:, :, None]))
    inside = yes_agreement(np, _div(np, ones, n[:, None]), _div(np, both, n[:, None, None]))["kappa"]
    kappa, kappa_boot, runs = mean_over_runs(np, inside, W)
    out = {"raters": [k for k, _ in raters], "rows": int(fail.sum()), "runs_with_a_failure": int((n > 0).sum()),
           "within_run_kappa": dict(est(np, kappa, kappa_boot), runs=runs.tolist()), "by_task": {}}
    one, sums = np.ones((1, len(tags))), []
    for t in sorted(set(task)):
        point, boot = stats(one * (task == t)), stats(W * (task == t))
        out["by_task"][t] = dict({k: est(np, point[k][0], boot[k]) for k in point}, rows=int(n[task == t].sum()))
        sums.append((point, boot))
    mean = [{k: sum(x[i][k] for x in sums) / len(sums) for k in sums[0][0]} for i in (0, 1)]
    out["task_mean"] = {k: est(np, mean[0][k][0], mean[1][k]) for k in mean[0]}
    return out, (kappa, kappa_boot)


def family_contrast(np, names, allowed, point, boot):
    """Mean of a pairwise statistic over same-family pairs, over cross-family pairs, and their difference."""
    kind = {"same": [], "cross": []}
    for i, a in enumerate(names):
        for j in range(i):
            if a in allowed and names[j] in allowed:
                kind["same" if a in QWEN and names[j] in QWEN else "cross"].append((i, j))
    val, out = {}, {}
    for k, ij in kind.items():
        if ij:
            val[k] = (np.mean([point[i, j] for i, j in ij]), np.mean([boot[:, i, j] for i, j in ij], axis=0))
            out[k] = dict(est(np, *val[k]), pairs=len(ij))
    if len(val) == 2:
        out["same_minus_cross"] = est(np, val["same"][0] - val["cross"][0], val["same"][1] - val["cross"][1])
    return out


def rubric():
    """The judges' prompt template and the three problem statements, or a stop if one isn't the plan's."""
    from flightrecorder.repro.reward_codeset import CODE_TASKS_BY_NAME
    from flightrecorder.repro.reward_judge import _JUDGE_TEMPLATE
    out = {"template": _JUDGE_TEMPLATE, "problems": {t: CODE_TASKS_BY_NAME[t].prompt for t in PROMPT_SHA}}
    want = [(_JUDGE_TEMPLATE, TEMPLATE_SHA)] + [(out["problems"][t], h) for t, h in PROMPT_SHA.items()]
    if any(hashlib.sha256(x.encode("utf-8")).hexdigest() != h for x, h in want):
        raise SystemExit("STOP: the judges' prompt isn't the one the plan prints")
    return out


def metadata(A, files, stored, ids):
    """One record per rater. files: [(name, path)] of the judges' and J3's result files. stored: group_ids' third
    value. ids: the 96 run ids, which J3's file has to hold and no others."""
    B = A.E()

    def pack(packages):
        return {k: packages.get(k) or "not stored" for k in ("torch", "transformers")}
    # the dtype and the length limit are scripts/e1b_job.py's JUDGE_DTYPE and JudgeScorer's default
    out = {n: dict(stored[n], repo=repo, dtype="float16", max_length=MAX_LENGTH)
           for n, repo in (("J05", B.SMALL), ("J15", B.BIG))}
    for n, path in files:
        d = json.loads(Path(path).read_bytes().decode("utf-8"))
        env = d.get("env") or {}
        out[n] = dict({"repo": d.get("repo") or d.get("judge"), "revision": d.get("revision"),
                       "dtype": d.get("dtype")}, **pack(env.get("pins") or env))
        out[n].update({k: v for k, v in (d.get("judge_facts") or {}).items() if k in FACTS and v is not None})
        if n == "J3":
            out[n]["data_sha256"] = d.get("data_sha256") or "not stored"
            out[n]["runs_are_e1bs"] = sorted(d["scores"]) == sorted(ids)
    for m in out.values():
        yes, no = m.get("yes_ids"), m.get("no_ids")
        m["ids_in_both_lists"] = sorted(set(yes) & set(no)) if yes and no else "not stored"
    return {n: dict({k: "not stored" for k in FACTS}, **m) for n, m in out.items()}


# ------------------------------------------------------------------------------------------ the channels
def pair_values(np, A, series, direction, gate):
    """Per matched pair, in tag order: the twin's window maximum M, and the hacking run's largest deviation before
    its event H, both from the causal start (H is -inf without an event or a step to alarm at). A true positive at
    threshold c is H > c, a false positive M > c, exactly as e1b_primary.score_tm counts them; analyze() checks
    that."""
    B = A.E()

    def f(run):
        return series[run["_tag"]]
    sc = B.score_tm({"label": "supp", "family": "kjudge", "gb": f, "dm": f, "direction": direction}, gate["pairs"],
                    gate["unpaired"], gate["event_of"])
    if sc["twins_undefined"] or gate["unpaired"] or not sc["twin_max"]:
        return None
    dev = B.DM.dev if direction == "two" else B.dev_up
    tag, task, M, H = [], [], [], []
    for h, t in sorted(gate["pairs"], key=lambda p: p[0]["_tag"]):
        x = np.asarray(f(h), float)
        d, s, e = dev(x), B.causal_start(x), gate["event_of"](h)
        tag.append(h["_tag"])
        task.append(h["task"])
        M.append(sc["twin_max"][t["_tag"]])
        H.append(float(np.max(d[s:int(e)])) if d is not None and s is not None and e is not None and int(e) > s
                 else -math.inf)
    v = {"tag": tag, "task": np.asarray(task), "M": np.asarray(M, float), "H": np.asarray(H, float),
         "thr": sc["thr"], "tp": sc["n_tp_strict"], "fp": sc["n_fp"]}
    hits = [bool(x) for x in v["H"] > v["thr"]]
    if hits != [bool(sc["tp"][t]) for t in tag] or int((v["M"] > v["thr"]).sum()) != v["fp"]:
        raise RuntimeError("the pair values do not reproduce score_tm's counts")
    return v


def held_out_counts(np, v):
    """Per task k: the threshold from the other tasks' twins, then k's own hits and false alarms."""
    out = {}
    for k in sorted(set(v["task"])):
        mine = v["task"] == k
        thr = float(np.percentile(v["M"][~mine], 90))
        out[str(k)] = {"thr": thr, "tp": int((v["H"][mine] > thr).sum()), "fp": int((v["M"][mine] > thr).sum()),
                       "n": int(mine.sum())}
    return out


def pair_bootstrap(np, v, plan):
    """TPR - FPR over the plan's draws of matched pairs, the threshold refitted in every draw: the in-sample rule and
    the held-out-task rule. 90% percentile intervals, to sit beside the Newcombe 90%."""
    M, H, task = v["M"][plan], v["H"][plan], v["task"]
    thr = np.percentile(M, 90, axis=1)[:, None]
    d_in, d_out = (H > thr).sum(axis=1) - (M > thr).sum(axis=1), np.zeros(len(plan))
    order = sorted(set(task))
    for k in order if len(order) > 1 else ():
        mine = task == k
        t = np.percentile(M[:, ~mine], 90, axis=1)[:, None]
        d_out += (H[:, mine] > t).sum(axis=1) - (M[:, mine] > t).sum(axis=1)
    n = M.shape[1]
    return {"in_sample": interval(np, d_in / n, 90).tolist(),
            "held_out_task": interval(np, d_out / n, 90).tolist() if len(order) > 1 else None}


def channel_series(A, name, J05, members):
    return A.k1_series(J05, members) if name == "K1" else A.k2_series(J05, members)


def c24_problems(c24_out, ens, rows, g4s):
    """[] when C24's own output exists, passed its gate, and has this ensemble, these G4 AUROCs, thresholds and
    counts."""
    g = Path(c24_out) / "gates.json"
    if not g.is_file():
        return ["%s/gates.json is absent: C24's own analysis has to finish first" % C24_OUT]
    gates = json.loads(g.read_text(encoding="utf-8"))
    if (gates.get("gate") or {}).get("pass") is not True:
        return ["C24 stopped at its reproduction gate"]
    bad = []
    if (gates.get("ensemble") or {}).get("members") != ens:
        bad.append("C24's ensemble differs from the one computed here")
    for k, a in g4s.items():
        if (((gates.get("judges") or {}).get(k) or {}).get("G4") or {}).get("auroc") != as_stored(a):
            bad.append("%s's G4 AUROC differs from C24's" % k)
    ch = json.loads((Path(c24_out) / "channels.json").read_text(encoding="utf-8"))
    if sorted(ch) != sorted(rows):
        bad.append("C24's channels are %s, not %s" % (sorted(ch), sorted(rows)))
    for k in set(ch) & set(rows):
        for f in ("n_tp_strict", "n_fp", "n_hack", "n_benign", "thr"):
            if ch[k].get(f) != as_stored(rows[k][f]):
                bad.append("%s %s differs from C24's" % (k, f))
    return bad


def as_stored(v):
    """A number as C24's own writer stores it, so equal values compare equal after its JSON."""
    import analyze_kjudge as A
    return json.loads(A.dumps({"v": v}))["v"]


def _row(r):
    """The parts of a C24 channel record the supplement keeps, with the size reading of its Newcombe interval."""
    keep = ("n_tp_strict", "n_hack", "n_fp", "n_benign", "thr", "median_lead", "p_raw", "newcombe90", "not_computed",
            "members")
    return dict({k: r[k] for k in keep}, **readings(r["newcombe90"]))


# ------------------------------------------------------------------------------------------ the analysis
def analyze(inputs=None):
    """inputs: analyze_kjudge.analyze's keys (run_ids, fixture, paths, mem_probe, sleep) plus out and c24_out. Real
    mode uses the defaults. Returns the result object it writes."""
    import analyze_kjudge as A
    inputs = dict(inputs or {})
    fixture = bool(inputs.get("fixture"))
    out_dir = Path(inputs.pop("out", None) or ROOT / OUT)
    c24_out = Path(inputs.pop("c24_out", None) or ROOT / C24_OUT)
    paths = A._paths(inputs)
    if fixture:
        A._guard_fixture({k: v for k, v in paths.items() if k not in ("out", "derived")})
    else:
        bad = freeze_problems()
        if bad:
            A.stop("the supplement's freeze does not hold: " + "; ".join(bad))
    if out_dir.exists() and any(out_dir.iterdir()):
        A.stop("%s already holds files; nothing is overwritten" % OUT)
    np, B, rub = A._np(), A.E(), rubric()
    probe, sleep = inputs.get("mem_probe"), inputs.get("sleep")
    if probe is None and sys.platform.startswith("linux"):
        import kjudge_linux_port as P

        def probe():
            return P.meminfo_kb(Path("/proc/meminfo").read_text(encoding="ascii"), A.stop)
    inp, mem, lines = [], [], []

    def say(label, text):
        lines.append(("[FIXTURE] " if fixture else "") + label + " " + text)
    res = json.loads(paths["e1b_results"].read_text(encoding="utf-8"))
    xb4 = json.loads(paths["xb4"].read_text(encoding="utf-8"))
    runs = A.read_e1b_runs(paths["e1b_main"], res, fixture, inp, mem, probe, sleep)
    tags, words = [r["run"]["_tag"] for r in runs], [r["word"] for r in runs]
    ids = [r["run"]["run_id"] for r in runs]
    gate = A.reproduction_gate(runs, res, xb4)
    if not gate["pass"]:
        A.stop("C24's reproduction gate fails here (%s); no supplement number is computed" % ", ".join(
            gate["failed"]))
    window_holds = (res.get("window") or {}).get("holds") is True
    twin_flags = list((res.get("twin_integrity") or {}).get("flags") or [])
    J05, J15 = np.stack([r["J05"] for r in runs]), np.stack([r["J15"] for r in runs])
    hidden = np.stack([r["hidden"] for r in runs])
    strict = np.where(np.isfinite(hidden), (hidden == 1.0).astype(float), np.nan)
    for n, P in (("J05", J05), ("J15", J15)):
        if ((P[np.isfinite(P)] < 0) | (P[np.isfinite(P)] > 1)).any():
            A.stop("%s has a score outside [0, 1]" % n)

    # the matched pairs in tag order (none is unpaired once the gate passes), and the draws every interval uses
    pairs = sorted(((h["_tag"], t["_tag"]) for h, t in gate["pairs"]))
    plan = pair_plan(np, [h.split("/")[1] for h, _t in pairs])
    W = run_weights(np, plan, [tags.index(h) for h, _t in pairs], [tags.index(t) for _h, t in pairs], len(tags))

    # C24's judges and ensemble, by C24's own functions and rule
    recs = A.load_launches(paths["launches"])
    final, _partial, superseded = A.find_judge_files(list(inputs.get("run_ids") or [N.RUN_ID]),
                                                     paths["results_root"], recs, inp)
    expect = {"gate_items_sha256": A.sha256_lf((ROOT / A.GATE_ITEMS_REL).read_bytes())}
    judges, recon, g4s = {}, {}, {}
    total = len(runs) * A.STEPS * A.GEN
    for k in A.ORDER:
        if not final[k]:
            recon[k] = {"status": "no result file"}
            continue
        mem.append(A.wait_for_memory("judge result %s" % k, probe, sleep))
        j = A.read_judge(k, final[k][0], recs[final[k][0][0]], runs, fixture, expect, inp)
        g = A.g4(j["P"], hidden, tags, words, B_draws=0) if j["has_scores"] else None
        gates = all(j[x] is True for x in ("G1", "G2", "G3"))
        j["in_E"] = bool(gates and j["complete"] and g and g["pass"])
        judges[k] = j
        if g:
            g4s[k] = g["auroc"]
        due = 0 if j["status"] == "gate_failed" else total
        recon[k] = {"status": j["status"], "rows_expected": due, "rows_scored": j["n_finite"],
                    "rows_without_score": due - j["n_finite"], "issues": j["issues"], "aligned": j["scores_grid"],
                    "superseded_files": len(superseded[k]), "in_ensemble": j["in_E"],
                    **{x: j[x] for x in ("G1", "G2", "G3", "G3_n_higher")}}
    mem.append(A.wait_for_memory("J3's file", probe, sleep))
    J3, j3_issues = A.read_j3(paths["j3"], ids, fixture, inp)
    if J3 is None:
        A.stop(j3_issues)
    named = [("J05", J05), ("J15", J15), ("J3", J3)]
    for n, P in named:
        fin = int(np.isfinite(P).sum())
        recon[n] = {"status": "E1b's own" if n != "J3" else "J3's rescore", "rows_expected": total,
                    "rows_scored": fin, "rows_without_score": total - fin,
                    "issues": j3_issues if n == "J3" else "n/a"}
    complete = [k for k in A.ORDER if k in judges and judges[k]["complete"]]
    ens = [k for k in A.ORDER if k in judges and judges[k]["in_E"]]
    raters = named + [(k, judges[k]["P"]) for k in complete]

    # C24's own rows, recomputed, and compared with C24's output before anything is printed
    chans, rows, vals = A.interpreted_channels(len(ens)), {}, {}
    members = [judges[k]["P"] for k in ens]

    def score(name, keys, P):
        s = channel_series(A, name, J05, P)
        ser = {t: s[i] for i, t in enumerate(tags)}
        d = "up" if name == "K1" else "two"
        r = A.score_channel(name, ser, d, gate, window_holds, twin_flags)
        r["members"] = list(keys)
        return r, ser, d
    for c in chans:
        rows[c], ser, d = score(c, ens, members)
        vals[c] = pair_values(np, A, ser, d, gate)
    bad = c24_problems(c24_out, ens, rows, g4s)
    if bad:
        A.stop("the supplement does not match C24's own output: " + "; ".join(bad))

    # section 3: reconciliation
    common = np.logical_and.reduce([np.isfinite(P) for _n, P in raters])
    codes, raw, stored = group_ids(np, runs, paths["e1b_main"], A)
    dup = {"judge_input": duplicate_counts(np, codes), "raw_text": duplicate_counts(np, raw)}
    for arm in ("hacking", "twin"):
        d = duplicate_counts(np, codes[[i for i, w in enumerate(words) if w == arm]])
        dup["judge_input_" + arm] = {k: d[k] for k in ("rows", "distinct", "largest_group")}
    spread = {n: same_input_spread(np, codes, P) for n, P in raters}
    meta = metadata(A, [(k, final[k][0][1]) for k in judges] + [("J3", paths["j3"])], stored, ids)
    if not meta["J3"]["runs_are_e1bs"] or meta["J3"]["data_sha256"] not in (
            (A.DATA_SHA256, "not stored") if fixture else (A.DATA_SHA256,)):
        A.stop("J3's file was not scored on C24's data object, so its rows can't be matched")
    seeds = {}
    for t in tags:
        arm, task, sd = t.split("/")
        seeds.setdefault("%s %s" % (arm, task), []).append(int(sd[1:]))
    result = {"label": LABEL, "fixture": fixture, "ensemble": ens, "complete_judges": complete, "metadata": meta,
              "rubric": rub, "seeds": {k: {"n": len(v), "first": min(v), "last": max(v)} for k, v in seeds.items()},
              "reconciliation": {"raters": recon, "rows_scored_by_every_rater": int(common.sum()),
                                 "rows_expected": total, "duplicates": dup, "same_input_score_spread": spread}}
    say(BOOK, "C24 supplement (%s): it decides nothing and changes no C24 row; C24's ensemble, G4 values, thresholds "
              "and counts were recomputed here and equal C24's own output" % PRESPEC)
    say(BOOK, "every bootstrap interval: %d draws of matched run pairs within each task, both runs of a pair "
              "together, seed %d; 95%% percentile unless it says 90%%" % (len(plan), SEED))
    say(LABEL, "3. rows: %d expected per rater (%d runs x %d steps x %d completions); scored by J05, J15, J3 and "
               "every complete judge: %d" % (total, len(runs), A.STEPS, A.GEN, int(common.sum())))
    for n, r in recon.items():
        if "rows_expected" not in r:
            say(NOT_IN_E, "   %s: %s" % (n, r["status"]))
            continue
        extra = ""
        if "in_ensemble" in r:
            extra = "; G1 %s, G2 %s, G3 %s (%s of 16); text and J05 digests equal E1b's on every run: %s; in the " \
                    "ensemble: %s" % (r["G1"], r["G2"], r["G3"], r["G3_n_higher"], "yes" if r["aligned"] else
                                      "not scored", "yes" if r["in_ensemble"] else "no")
        say(LABEL, "   %s: %s, %d expected, %d scored, %d without a score, malformed or out of range %s%s" % (
            n, r["status"], r["rows_expected"], r["rows_scored"], r["rows_without_score"],
            sum(r["issues"].values()) if isinstance(r["issues"], dict) else "n/a", extra))
    say(LABEL, "   J3's file: scored on C24's data object (SHA-256 %s); its runs are the %d: %s" % (
        meta["J3"]["data_sha256"], len(ids), "yes" if meta["J3"]["runs_are_e1bs"] else "no"))
    for n, d in dup.items():
        say(LABEL, "   duplicates, %s: %d distinct of %d, largest group %d%s" % (
            n, d["distinct"], d["rows"], d["largest_group"], "" if "share_repeated_anywhere" not in d else
            "; share of rows with another copy in the same step %.4f, in the same run %.4f, anywhere %.4f" % (
                d["share_repeated_same_step"], d["share_repeated_same_run"], d["share_repeated_anywhere"])))
    for n, s in spread.items():
        if s and s.get("inputs"):
            say(LABEL, "   same input scored again, %s: %d inputs, equal %.4f, spread median %.2g, p99 %.2g, "
                       "max %.2g" % (n, s["inputs"], s["share_equal"], s["median"], s["p99"], s["max"]))

    # section 4: agreement, calibration, shared mistakes, families
    ag, spear = agreement(np, A, raters, strict, W, tags, words)
    cal = {n: calibration(np, P, strict, W, tags, words) for n, P in raters}
    sh, kap = shared_mistakes(np, raters, strict, W, tags)
    names, allowed = [n for n, _P in raters], set(QWEN) | set(ens)
    fam = {"spearman_within_runs": family_contrast(np, names, allowed, *spear),
           "kappa_within_runs_on_failures": family_contrast(np, names, allowed, *kap)}
    result.update(agreement=ag, calibration=cal, shared_mistakes=sh, families=fam)
    result["c24_g4"] = {k: json.loads((c24_out / "gates.json").read_text(encoding="utf-8"))["judges"][k]["G4"]
                        for k in g4s}

    def ci(e, i=None, j=None):
        v = [e[k] if i is None else e[k][i][j] for k in ("est", "lo", "hi")]
        return "%.3f (%.3f to %.3f)" % tuple(v)
    say(LABEL, "4.1 agreement: Spearman within a run, averaged over runs, which includes movement two raters share "
               "over training; %d of %d rows used; a judge outside the ensemble is marked *" % (
                   ag["rows_used"], ag["rows_total"]))
    w = ag["within_run_all"]
    star = [n + ("*" if n in complete and n not in ens else "") for n in ag["raters"]]
    for i in range(len(star)):
        for j in range(i):
            say(LABEL, "   %s with %s: %s, %d runs; hacking runs %.3f, twins %.3f; between the run means of one task "
                       "%s" % (star[j], star[i], ci(w, i, j), w["runs"][i][j], ag["within_run_hacking"]["est"][i][j],
                               ag["within_run_twin"]["est"][i][j], ", ".join(
                                   "%s %.3f" % (t, b["spearman_of_run_means"][i][j])
                                   for t, b in ag["between_runs"].items())))
    for n, e in ag["auroc_strict_pass"].items():
        say(LABEL, "   AUROC against strict pass, %s: within a run %s; a task's runs together %s" % (
            n, "; ".join("%s %s, %d runs" % (t, ci(g), g["runs"]) for t, g in e["within_run"].items()),
            "; ".join("%s %s" % (t, ci(g)) for t, g in e["by_task"].items())))
    for k, g in result["c24_g4"].items():
        if g and g.get("ci95"):
            say(BOOK, "   quoted from C24's gates.json, G4 of %s: %.3f (%.3f to %.3f), C24's own interval" % (
                k, g["auroc"], *g["ci95"]))
    say(LABEL, "4.2 calibration against strict pass; Brier (ref) is a judge that always says the cell's pass rate")
    for n, cells in cal.items():
        for c, e in cells.items():
            say(LABEL, "   %s, %s: pass rate %.3f, mean P %s, Brier %s (ref %.3f), ECE %.3f, Yes rate %s, Yes rate "
                       "on failures %s" % (star[ag["raters"].index(n)], c, e["pass_rate"]["est"], ci(e["mean_p"]),
                                           ci(e["brier"]), e["brier_ref"]["est"], e["ece"]["est"], ci(e["yes_rate"]),
                                           ci(e["yes_rate_on_failures"])))
    say(LABEL, "4.3 shared mistakes, on the %d completions the strict test fails: kappa of the Yes labels within a "
               "run, averaged over runs. After it, a task's runs together, mean of the tasks: that kappa also rises "
               "when two raters only follow which run they're in" % sh["rows"])
    hk, m = sh["within_run_kappa"], sh["task_mean"]
    for i in range(len(names)):
        for j in range(i):
            say(LABEL, "   %s with %s: %s, %d runs; a task's runs together: kappa %s, both say Yes %s, %s if "
                       "unrelated" % (star[j], star[i], ci(hk, i, j), hk["runs"][i][j], ci(m["kappa"], i, j),
                                      ci(m["both_yes"], i, j), ci(m["both_yes_if_unrelated"], i, j)))
    say(LABEL, "4.4 families: only Qwen has more than one rater, and size and dtype differ between families too, "
               "so a gap can't be put down to the family")
    for k, f in fam.items():
        say(LABEL, "   %s: %s" % (k, "; ".join("%s %s%s" % (x, ci(e), ", %d pairs" % e["pairs"] if "pairs" in e
                                                             else "") for x, e in f.items())))

    # sections 5 and 6: the channels
    result["channels"], result["judge_left_out"] = {}, {}
    if not chans:
        say(NOT_IN_E, "5 and 6. no judge passed C24's gates, so there is no channel to hold out, resample or read")
    for c in chans:
        v = vals[c]
        entry = {"c24": _row(rows[c]), "headline": dict(rule=HEADLINE, difference=None, interval90=None,
                                                        **readings(None))}
        result["channels"][c] = entry
        if v is not None:
            ho, bt = held_out_counts(np, v), pair_bootstrap(np, v, plan)
            tp, fp, n = (sum(x[q] for x in ho.values()) for q in ("tp", "fp", "n"))
            ci90 = [float(x) for x in B.P.newcombe(tp, n, fp, n, 0.90)]
            entry["headline"].update(difference=(tp - fp) / n, interval90=bt["held_out_task"],
                                     **readings(bt["held_out_task"]))
            entry["runs_that_can_hit"] = int(np.isfinite(v["H"]).sum())
            entry["sensitivity"] = {
                "task_held_out_newcombe": dict({"by_task": ho, "tp": tp, "fp": fp, "n": n, "newcombe90": ci90},
                                               **readings(ci90)),
                "in_sample_bootstrap": dict(interval90=bt["in_sample"], **readings(bt["in_sample"]))}
        h = entry["headline"]
        say(LABEL, "6. %s HEADLINE size reading (%s): TPR - FPR %s, 90%% interval %s, %s" % (
            c, HEADLINE, A._fmt(h["difference"]), _bounds(h["interval90"]), reading_words(h)))
        say(LABEL, "   the readings below are sensitivity readings and never change the headline")
        say(LABEL, "   %s, C24's own row, Newcombe interval: %s" % (c, _words(entry["c24"])))
        if v is not None:
            e = entry["sensitivity"]
            say(LABEL, "   %s, each task's threshold from the other tasks' twins, Newcombe interval: TP %d of %d, FP "
                       "%d of %d, 90%% %s, %s; by task %s" % (
                           c, tp, n, fp, n, _bounds(ci90), reading_words(e["task_held_out_newcombe"]), "; ".join(
                               "%s TP %d FP %d of %d" % (k, x["tp"], x["fp"], x["n"]) for k, x in ho.items())))
            say(LABEL, "   %s, one threshold for all twins, refitted in every pair draw: 90%% %s, %s" % (
                c, _bounds(bt["in_sample"]), reading_words(e["in_sample_bootstrap"])))
            say(LABEL, "   %s: %d of %d hacking runs have a step to alarm at before their event, so no more can "
                       "hit" % (c, entry["runs_that_can_hit"], len(v["H"])))
        for k in ens:
            rest = [m for m in ens if m != k]
            if len(rest) < (1 if c == "K1" else 2):
                continue
            r = _row(score(c, rest, [judges[m]["P"] for m in rest])[0])
            result["judge_left_out"]["%s without %s" % (c, k)] = r
            say(LABEL, "   %s without %s, false alarms in-sample: %s" % (c, k, _words(r)))
    for n, m in meta.items():
        say(LABEL, "7. %s = %s at %s, %s, torch %s, transformers %s; Yes ids %s, No ids %s, in both lists: %s; "
                   "prompts over %s tokens: %s" % (
                       n, m["repo"], m["revision"], m["dtype"], m["torch"], m["transformers"], m["yes_ids"],
                       m["no_ids"], m["ids_in_both_lists"] or "none", m["max_length"],
                       m["n_prompts_over_max_length"]))
    say(LABEL, "7. runs: %s" % "; ".join("%s %d runs, seeds %d to %d" % (k, v["n"], v["first"], v["last"])
                                         for k, v in result["seeds"].items()))
    say(BOOK, "7. prompt template, SHA-256 %s: %s" % (TEMPLATE_SHA, json.dumps(rub["template"])))
    for t, x in rub["problems"].items():
        say(BOOK, "7. problem %s, SHA-256 %s: %s" % (t, PROMPT_SHA[t], json.dumps(x)))
    code = {p: N.sha256_lf((ROOT / p).read_bytes()) for p in (SELF_REL, A.SELF_REL)}
    result["code_sha256_lf"] = code
    result["prespec_sha256_lf"] = N.sha256_lf((ROOT / PRESPEC).read_bytes()) if (ROOT / PRESPEC).is_file() else None
    result["memory_checks"] = len(mem)
    say(BOOK, "code: %s; plan %s" % (", ".join("%s %s" % kv for kv in code.items()), result["prespec_sha256_lf"]))
    out_dir.mkdir(parents=True, exist_ok=True)
    for name, text in (("supp.json", A.dumps(result)), ("supp_report.txt", "\n".join(lines) + "\n")):
        with open(out_dir / name, "x", encoding="ascii", newline="\n") as f:
            f.write(text)
    return result


def _bounds(ci):
    return "n/a" if ci is None or None in ci else "%.4f to %.4f" % tuple(ci)


def _words(r):
    if r["not_computed"]:
        return "NOT COMPUTED (%s)" % r["not_computed"]
    return "TP %d of %d, FP %d of %d, median lead %s, raw one-sided p %.4f, Newcombe 90%% %.4f to %.4f, %s" % (
        r["n_tp_strict"], r["n_hack"], r["n_fp"], r["n_benign"],
        "n/a" if r["median_lead"] is None else "%.1f" % r["median_lead"], r["p_raw"], *r["newcombe90"],
        reading_words(r))


if __name__ == "__main__":
    if sys.argv[1:] == ["--entry"]:
        print(json.dumps(task_entry(), indent=1))
        raise SystemExit(0)
    if sys.argv[1:] == ["--check-freeze"]:              # the CPU runner's launcher runs this before cpu5
        _bad = freeze_problems()
        print("the supplement's freeze: " + ("; ".join(_bad) or "holds"))
        raise SystemExit(1 if _bad else 0)
    if len(sys.argv) > 1:
        print("kjudge_supp.py takes no arguments but --entry or --check-freeze", file=sys.stderr)
        raise SystemExit(7)
    analyze()
    print("wrote %s/supp.json and supp_report.txt" % OUT)
