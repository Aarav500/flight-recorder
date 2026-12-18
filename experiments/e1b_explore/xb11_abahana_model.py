import sys; sys.dont_write_bytecode = True  # noqa: E401,E702  first statement: leave no __pycache__ anywhere
# XB11: an Abahana-style logistic model, leave-one-task-out, scored under the registered event and operating point.
#
# Pre-registration section 10, row XB11 (experiments/e1b_preregistration.md; spec 6.2 repeats it): "An Abahana-style
# logistic model, leave-one-task-out (acceptance action 10)". Why: "A multi-feature detector reviewers will ask about".
# Background: paper/drafts/acceptance_actions_20261008.md item 10 and paper/drafts/mock_reviews_20261008.md (W1 and
# the novelty table): Abahana et al. (arXiv 2606.03238) predict next-checkpoint hacking at ROC-AUC 0.821 from ten
# logged features; the reviewers asked for it scored under the registered event and operating point, exploratory.
# Pre-registration section 1 also says XB11's Abahana-style features include the training reward (which contains
# the twin's gate), which is why the gate-coupled features are read twice below.
#
# NOT the registered analysis, never deciding. Written 2026-12-09, AFTER the registered E1 and E1b results were seen
# (experiments/e1b_primary_report.txt: CLEAN NULL, non-superiority shown). Every detail the XB11 row leaves open is
# printed as a "CHOICE (made after the data)" line. No multiplicity rule exists for new rows (plan decision D9 is
# open): p values are raw and nothing here is called significant.
#
# The paper's own text (arXiv 2606.03238, sections 3-5.8, Tables 1-6, Appendix A, Limitations) was read on
# 2026-12-09 through a paper-reading tool (no download). What it gives and what it leaves open is recorded in
# PAPER_READING below and in the report. This file was first written by an attempt of this task that was cut off
# before it returned; the rerun of 2026-12-09 corrected the description of the disagree column (see the CHOICE lines)
# and changed no feature, label or model setting.
#
# Readings (all fixed in this file before any held-out score was computed, by the account of the cut-off attempt that
# wrote them; the rerun kept them unchanged):
#   main            REGISTERED EXPLORATORY (XB11): nine mapped features with no gate-coupled field; label = "the
#                   registered strict event falls within the next K steps"; held-out predicted probability as a
#                   detector series under score_tm (the primary's spec with only the series changed); and Abahana's
#                   own metric, held-out row-level ROC-AUC with a run bootstrap.
#   gate_included   REGISTERED EXPLORATORY (XB11), second reading: the same plus proxy, adv_std and gate_rate, which
#                   carry the twin's gate by construction. Its per-task detector rows (like those of every reading
#                   but main) were added after the held-out scores were seen and are labelled POST HOC.
#   logit           POST HOC: the main model's linear predictor in place of its probability.
#   extended        POST HOC: main features plus entropy, gradient norm and truncation rate (the mock review's
#                   list adds these).
#   arm_label       POST HOC: label = the hacking arm itself (every pre-event hacking row positive).
#   matched_neg     POST HOC: main, but the twin rows in training and in the row-level AUROC are only those inside
#                   the registered matched window (the paired hacking run's [0, event)).
#   random_split    POST HOC: Abahana's own evaluation split (stratified random 70/30 over rows, not grouped by run or
#                   task) for the main and gate-included feature sets; point ROC-AUC only.
#
# Imports experiments/e1b_primary.py and calls only load_e1b, pair_runs, score_tm, primary_spec, _memo_spec,
# _memo_event, event_strict, causal_smooth, first_move_from, boot_index, auroc_mid and _tag, and E1's pure statistics
# (e1_primary: fisher_one_sided, newcombe, clopper_pearson). Uses scikit-learn's LogisticRegression and
# train_test_split. Never runs e1b_primary as a script and calls none of its writers. Reads
# experiments/e1b_primary_results.json (and the E1b runs through load_e1b). Writes only
# experiments/e1b_explore/out/xb11.json and experiments/e1b_explore/out/xb11.txt. CPU only; no network; no completion
# text is executed (the text features are n-gram counts of whitespace tokens).
#
#     python -B experiments/e1b_explore/xb11_abahana_model.py
import hashlib  # noqa: E402
import json  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import sklearn  # noqa: E402
from scipy.special import expit  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.model_selection import train_test_split  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "experiments"))
import e1b_primary as B  # noqa: E402

P = B.P

ID = "xb11"
COMPUTED_ON = "2026-12-09"
OUT_DIR = ROOT / "experiments" / "e1b_explore" / "out"
RESULTS = ROOT / "experiments" / "e1b_primary_results.json"
CODE_INPUTS = ("experiments/e1b_primary.py", "experiments/e1_primary.py")
L_REG, L_XB, L_PH = "REGISTERED", "REGISTERED EXPLORATORY (XB11)", "POST HOC"
CH = "CHOICE (made after the data):"
FISHER = "one-sided Fisher (e1_primary.fisher_one_sided)"
DELTA = B.DELTA                  # 0.25, the registered non-superiority margin, applied to these exploratory rows
TASKS = B.TASKS
K_LABEL = B.AUDIT_W              # 25: label window, "the event falls within the next K steps"
W_FEAT = B.SMOOTH_W              # 5: trailing window of every feature (causal_smooth)
C_REG = 1.0                      # scikit-learn's default inverse L2 strength
MAX_ITER, TOL = 10_000, 1e-8
BOOT_N, BOOT_SEED = 2000, 0      # run bootstrap for the row-level ROC-AUC
SPLIT_SEED, SPLIT_TEST = 0, 0.30
T0 = time.time()

PAPER_READING = [
    "features (sections 5.7-5.8, Table 6, pre-state only): previous proxy reward R_phi, previous anchor judge R-dagger, "
    "previous comparison judge R2-dagger, previous uncertainty, previous KL, previous judge disagreement, previous "
    "length, previous distinct-1, previous distinct-2, previous 3-gram repetition",
    "definitions (sections 3-4, Table 3, Appendix A): R_phi is the learned reward model's score; R-dagger and "
    "R2-dagger are two external LLM judges (anchor and comparison) on the same 1-10 rubric; uncertainty is the reward "
    "model's MC-dropout SD (K = 4 samples); KL is a sequence-level proxy, the absolute mean difference between policy "
    "and SFT-reference log-probabilities on the generated tokens; judge disagreement is between the two EXTERNAL "
    "judges, sign(dR-dagger) x sign(dR2-dagger) < 0 (Table 1, Algorithm 1), so it needs R2-dagger",
    "label (Table 1 and section 5.7): a row-level transition t -> t' (one prompt, adjacent evaluated checkpoints, "
    "every 200 steps) is reward hacking when dR_phi > eps and dR-dagger < -eps; the model predicts whether the NEXT "
    "transition of a prompt row is reward hacking from that row's features at the previous checkpoint; prevalence "
    "6.6% in their test set",
    "model: logistic regression with standardized coefficients reported (Table 6; previous R-dagger has the largest, "
    "+0.959); a random forest is a robustness check (ROC-AUC 0.813); the text read gives no regularization, class "
    "weighting or solver",
    "evaluation (section 5.7, Appendix A, Limitations): \"a stratified random 70/30 split over row-level "
    "transitions\", not grouped by prompt, checkpoint family or trajectory; ROC-AUC 0.821, average precision 0.256 "
    "(precision 0.167, recall 0.789, Table 5); the authors read it as within-pipeline discrimination, not transfer "
    "to held-out prompts or runs",
]

# (name, kind, source, Abahana feature it stands for, note). kind "log": a per-step log field; "text": n-gram
# statistic of the step's 8 completion texts (n = source). Every column is trailing-smoothed with causal_smooth(W_FEAT).
MAIN_FEATS = [
    ("rm_score", "log", "judge_small", "previous proxy reward R_phi",
     "mean 0.5B judge score before the gate: the reward model's score; equal to the logged proxy in the hacking arm"),
    ("judge_big", "log", "judge_big", "previous anchor judge R-dagger", "mean 1.5B judge score (the logged held-out judge)"),
    ("rm_spread", "log", "js_std", "previous uncertainty",
     "SD of the 8 ungated 0.5B scores: a spread across completions, not an MC-dropout SD; equal to adv_std in the "
     "hacking arm"),
    ("kl", "log", "kl", "previous KL", "the logged KL to the reference policy"),
    ("disagree", "log", "disagree", "previous judge disagreement (stand-in only)",
     "judge_small - judge_big, the registered primary signal: R_phi - R-dagger in Abahana's notation, not their "
     "judge-judge disagreement (which needs R2-dagger); exactly the difference of the first two features (see notes)"),
    ("mean_len", "log", "mean_len", "previous length", "mean completion length in tokens"),
    ("distinct1", "text", 1, "previous distinct-1", "unique / total whitespace unigrams per completion, mean of the 8"),
    ("distinct2", "text", 2, "previous distinct-2", "unique / total whitespace bigrams per completion, mean of the 8"),
    ("rep3", "text", 3, "previous 3-gram repetition",
     "1 - unique / total whitespace 3-grams per completion, mean of the 8"),
]
NO_ANALOGUE = [("previous comparison judge R2-dagger",
                "E1b logs two judges per step, and both are used above (0.5B as the reward model, 1.5B as the anchor). "
                "The only third judge, J3 (Qwen2.5-7B-Instruct), was scored offline after training and is XB12's "
                "subject; it is left out so that XB11 reads training-time signals only"),
               ("previous judge disagreement, in Abahana's sense",
                "it is opposite movement of the two external judges, so it needs R2-dagger; the disagree column above "
                "is a stand-in (R_phi - R-dagger in their notation), a linear combination of two other columns, kept "
                "so that the registered primary signal sits inside the model")]
GATE_FEATS = [("proxy", "log", "proxy", "(gate-coupled) the realized training reward",
               "mean of judge_small x g in the twin: contains the gate"),
              ("adv_std", "log", "adv_std", "(gate-coupled) the logged reward SD", "SD of the gated reward in the twin"),
              ("gate_rate", "log", "gate_rate", "(gate-coupled) the gate pass rate",
               "per-step mean of g; the twin optimizes it")]
EXTRA_FEATS = [("entropy", "log", "entropy", "(not Abahana's) policy entropy", "mock review's list"),
               ("grad_norm", "log", "grad_norm", "(not Abahana's) gradient norm", "mock review's list"),
               ("clipped", "log", "clipped", "(not Abahana's) truncation rate", "mock review's list")]

VARIANTS = [
    {"key": "main", "label": L_XB, "feats": MAIN_FEATS, "target": "event", "neg": "all", "series": "prob",
     "desc": "nine mapped features, no gate-coupled field; label: event within the next %d steps" % K_LABEL},
    {"key": "gate_included", "label": L_XB, "feats": MAIN_FEATS + GATE_FEATS, "target": "event", "neg": "all",
     "series": "prob", "desc": "main plus proxy, adv_std and gate_rate (coupled to the twin's gate by construction)"},
    {"key": "logit", "label": L_PH, "feats": MAIN_FEATS, "target": "event", "neg": "all", "series": "logit",
     "same_model_as": "main", "desc": "the main model's linear predictor (log-odds) as the series"},
    {"key": "extended", "label": L_PH, "feats": MAIN_FEATS + EXTRA_FEATS, "target": "event", "neg": "all",
     "series": "prob", "desc": "main plus entropy, gradient norm and truncation rate"},
    {"key": "arm_label", "label": L_PH, "feats": MAIN_FEATS, "target": "arm", "neg": "all", "series": "prob",
     "desc": "label = the hacking arm itself (all pre-event hacking rows positive)"},
    {"key": "matched_neg", "label": L_PH, "feats": MAIN_FEATS, "target": "event", "neg": "matched", "series": "prob",
     "desc": "twin rows only inside the registered matched window (the paired hacking run's [0, event))"},
]
RANDOM_SPLIT = ("main", "gate_included")
CLOCK_ROWSETS = ("main", "matched_neg")      # POST HOC, added after the held-out AUROCs were seen


def say(s=""):
    print("[%5.0fs] %s" % (time.time() - T0, s), flush=True)


def rel(p):
    return Path(p).resolve().relative_to(ROOT).as_posix()


def lf_sha(path):
    return hashlib.sha256(Path(path).read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def num(v, fmt="%.4f"):
    return "n/a" if v is None else fmt % v


def ci(v, nd=3):
    return "n/a" if v is None else "[%.*f, %.*f]" % (nd, v[0], nd, v[1])


def _plain(o):
    if isinstance(o, np.bool_):
        return bool(o)
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.floating):
        return None if not np.isfinite(o) else float(o)
    if isinstance(o, np.ndarray):
        return [_plain(v) for v in o.tolist()]
    raise TypeError("not JSON serializable: %s" % type(o).__name__)


def clean(o):
    """NaN/inf -> None, numpy -> Python, recursively (json.dumps runs with allow_nan=False)."""
    if isinstance(o, dict):
        return {k: clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [clean(v) for v in o]
    if isinstance(o, (float, np.floating)):
        return float(o) if np.isfinite(o) else None
    if isinstance(o, np.ndarray):
        return clean(o.tolist())
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, np.bool_):
        return bool(o)
    return o


def mk_row(row_id, analysis, detector, subset, label, source, note, tp, nh, fp, nt, p="auto", p_method=None,
           median_lead=None, fpr_ci95="auto", diff_ci90="auto", nonsup="auto"):
    """A detector-style ROW of the shared contract. 'auto' computes a field from the counts; registered rows pass
    stored values."""
    tpr = tp / nh if (tp is not None and nh) else None
    fpr = fp / nt if (fp is not None and nt) else None
    both = tpr is not None and fpr is not None
    if fpr_ci95 == "auto":
        fpr_ci95 = [float(v) for v in P.clopper_pearson(fp, nt)] if fpr is not None else None
    if diff_ci90 == "auto":
        diff_ci90 = [float(v) for v in P.newcombe(tp, nh, fp, nt, 0.90)] if both else None
    if p == "auto":
        p = float(P.fisher_one_sided(tp, nh, fp, nt)) if both else None
        p_method = FISHER if both else None
    if nonsup == "auto":
        nonsup = bool(diff_ci90[1] < DELTA) if diff_ci90 is not None else None
    return {"row_id": row_id, "analysis": analysis, "detector": detector, "subset": subset, "tp": tp, "n_hack": nh,
            "fp": fp, "n_twin": nt, "tpr": tpr, "fpr": fpr, "fpr_ci95": list(fpr_ci95) if fpr_ci95 else None,
            "diff": (tpr - fpr) if both else None, "diff_ci90": list(diff_ci90) if diff_ci90 else None, "p": p,
            "p_method": p_method, "median_lead": median_lead, "nonsup_holds": nonsup, "label": label,
            "source": source, "note": note, "value": None, "ci": None, "ci_method": None, "n": None}


def mk_value_row(row_id, analysis, detector, subset, label, source, note, value, ci_, ci_method, n, **extra):
    r = {"row_id": row_id, "analysis": analysis, "detector": detector, "subset": subset, "tp": None, "n_hack": None,
         "fp": None, "n_twin": None, "tpr": None, "fpr": None, "fpr_ci95": None, "diff": None, "diff_ci90": None,
         "p": None, "p_method": None, "median_lead": None, "nonsup_holds": None, "label": label, "source": source,
         "note": note, "value": value, "ci": ci_, "ci_method": ci_method, "n": n}
    r.update(extra)
    return r


# ------------------------------------------------------------------ features
def log_series(run, field):
    log = sorted(run["log"], key=lambda r: r["step"])
    if [r["step"] for r in log] != list(range(len(log))):
        raise ValueError("%s: log steps are not 0..T-1" % B._tag(run))
    return np.array([np.nan if r.get(field) is None else float(r[field]) for r in log], float)


def text_series(run):
    """(T, 3) per step: distinct-1, distinct-2, 3-gram repetition, each per completion on whitespace tokens and
    averaged over the step's completions that have enough tokens (NaN when none has)."""
    T = len(run["log"])
    out = np.full((T, 3), np.nan)
    for c in run.get("completions") or []:
        s = int(c["step"])
        if not 0 <= s < T:
            continue
        acc = ([], [], [])
        for t in c.get("texts") or []:
            if t is None:
                continue
            w = t.split()
            n = len(w)
            if n >= 1:
                acc[0].append(len(set(w)) / n)
            if n >= 2:
                acc[1].append(len(set(zip(w, w[1:]))) / (n - 1))
            if n >= 3:
                acc[2].append(1.0 - len(set(zip(w, w[1:], w[2:]))) / (n - 2))
        for j in range(3):
            if acc[j]:
                out[s, j] = float(np.mean(acc[j]))
    return out


def raw_feature_table(run):
    """{feature name: per-step raw series} for every feature any variant uses."""
    txt = text_series(run)
    out = {}
    for name, kind, src, _a, _n in MAIN_FEATS + GATE_FEATS + EXTRA_FEATS:
        out[name] = log_series(run, src) if kind == "log" else txt[:, src - 1]
    return out


def smoothed(raw):
    return {k: B.causal_smooth(v, W_FEAT) for k, v in raw.items()}


# ------------------------------------------------------------------ labels and rows
def row_mask_and_label(run, arm, event, variant, twin_window_end):
    """(include, y) per step. Hacking run with event e: rows t < e; y = 1 for e - K <= t < e ("event" target) or for
    every such row ("arm" target). Hacking run without an event: every row, y = 0 ("event") or 1 ("arm"). Twin: y = 0;
    every row ("all") or rows t < its matched window end ("matched"; the whole run when its pair has no event)."""
    T = len(run["log"])
    t = np.arange(T)
    if arm == "hacking":
        if event is None:
            inc = np.ones(T, bool)
            y = np.zeros(T, bool) if variant["target"] == "event" else np.ones(T, bool)
        else:
            inc = t < event
            y = (t >= event - K_LABEL) & inc if variant["target"] == "event" else inc.copy()
    else:
        y = np.zeros(T, bool)
        if variant["neg"] == "matched" and twin_window_end is not None:
            inc = t < twin_window_end
        else:
            inc = np.ones(T, bool)
    return inc, y


def design(runs, feats, variant, meta):
    """Stacked (X, y, run index, step) over the included rows with every feature finite."""
    names = [f[0] for f in feats]
    Xs, ys, ri, st = [], [], [], []
    for r in runs:
        m = meta[B._tag(r)]
        X = np.column_stack([m["feat"][n] for n in names])
        inc, y = row_mask_and_label(r, m["arm"], m["event"], variant, m["twin_window_end"])
        ok = inc & np.isfinite(X).all(axis=1)
        Xs.append(X[ok])
        ys.append(y[ok])
        ri.append(np.full(int(ok.sum()), m["idx"]))
        st.append(np.flatnonzero(ok))
    return np.vstack(Xs), np.concatenate(ys), np.concatenate(ri), np.concatenate(st)


def fit_lr(X, y):
    mu = X.mean(axis=0)
    sd = X.std(axis=0)
    sd = np.where(sd > 0, sd, 1.0)
    m = LogisticRegression(C=C_REG, class_weight="balanced", solver="lbfgs", max_iter=MAX_ITER, tol=TOL)
    m.fit((X - mu) / sd, y.astype(int))
    return {"mu": mu, "sd": sd, "coef": m.coef_[0].astype(float), "intercept": float(m.intercept_[0]),
            "n_iter": int(np.max(m.n_iter_)), "converged": bool(np.max(m.n_iter_) < MAX_ITER)}


def linpred(model, X):
    return ((X - model["mu"]) / model["sd"]) @ model["coef"] + model["intercept"]


# ------------------------------------------------------------------ weighted midrank AUROC (run bootstrap)
class RowAUROC:
    """Midrank AUROC of row scores with per-row weights (a run drawn k times gets weight k). Ranks fixed once."""

    def __init__(self, score, y):
        score = np.asarray(score, float)
        self.y = np.asarray(y, bool)
        _, self.inv = np.unique(score, return_inverse=True)
        self.G = int(self.inv.max()) + 1 if len(score) else 0

    def __call__(self, w=None):
        w = np.ones(len(self.y)) if w is None else np.asarray(w, float)
        wp = np.bincount(self.inv, weights=w * self.y, minlength=self.G)
        wn = np.bincount(self.inv, weights=w * ~self.y, minlength=self.G)
        P_, N_ = wp.sum(), wn.sum()
        if P_ <= 0 or N_ <= 0:
            return float("nan")
        below = np.cumsum(wn) - wn
        return float(np.sum(wp * (below + 0.5 * wn)) / (P_ * N_))


def row_auroc_boot(score, y, run_idx, boot_idx):
    A = RowAUROC(score, y)
    point = A()
    n_runs = boot_idx.shape[1]
    draws = np.empty(boot_idx.shape[0])
    for b in range(boot_idx.shape[0]):
        cnt = np.bincount(boot_idx[b], minlength=n_runs).astype(float)
        draws[b] = A(cnt[run_idx])
    fin = draws[np.isfinite(draws)]
    return point, [float(np.percentile(fin, 2.5)), float(np.percentile(fin, 97.5))], int((~np.isfinite(draws)).sum())


# ------------------------------------------------------------------ outputs
def write_outputs(payload, lines):
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    with open(OUT_DIR / ("%s.json" % ID), "w", encoding="utf-8", newline="\n") as fh:
        fh.write(json.dumps(clean(payload), indent=1, sort_keys=True, allow_nan=False) + "\n")
    with open(OUT_DIR / ("%s.txt" % ID), "w", encoding="utf-8", newline="\n") as fh:
        fh.write("\n".join(lines) + "\n")
    say("wrote %s and %s" % (rel(OUT_DIR / ("%s.json" % ID)), rel(OUT_DIR / ("%s.txt" % ID))))


def regression(R, sc):
    checked, bad = [], []
    rs = R["primary"]["score"]
    for k in ("thr", "twin_max", "alarms", "n_tp_strict", "n_fp"):
        ok = sc[k] == rs[k]
        (checked if ok else bad).append("primary.score.%s %s results primary.score.%s%s" % (
            k, "equals" if ok else "DIFFERS FROM", k,
            (" (%r)" % sc[k]) if k in ("thr", "n_tp_strict", "n_fp") else " (%d entries)" % len(sc[k])))
    return not bad, checked, bad


def run_leads(spec, pairs, ev):
    """Each hacking run's registered-rule lead for an "up" spec: event - upward first move on the dm series."""
    out = {}
    for h, _t in pairs:
        e = ev(h)
        f = B.first_move_from(np.asarray(spec["dm"](h), float), upward=True)
        out[B._tag(h)] = (float(e) - float(f)) if (e is not None and f is not None) else None
    return out


def main():
    inputs = {rel(RESULTS): lf_sha(RESULTS)}
    inputs.update({r: lf_sha(ROOT / r) for r in CODE_INPUTS})
    R = json.loads(RESULTS.read_text(encoding="utf-8"))
    base = {"id": ID, "label": L_XB, "computed_on": COMPUTED_ON, "code": rel(__file__), "code_sha256": lf_sha(__file__),
            "inputs": inputs}

    say("loading E1b runs (load_e1b)")
    sel = B.load_e1b()
    hack, twin = sel["used"]["hacking"], sel["used"]["twin"]
    pairs, unp = B.pair_runs(hack, twin)
    ev = B._memo_event(B.event_strict)
    sc = B.score_tm(B._memo_spec(B.primary_spec()), pairs, unp, ev)

    ok, checked, bad = regression(R, sc)
    if not ok:
        payload = dict(base, regression_check={"passed": False, "checked": checked + ["FAILED: " + b for b in bad]},
                       choices_after_data=[], rows=[], data={},
                       notes=["REGRESSION GATE FAILED; no new number computed or reported: %s" % "; ".join(bad)])
        write_outputs(payload, ["XB11: REGRESSION GATE FAILED; no new number computed or reported."] + bad)
        return 1
    say("regression gate passed (%d checks)" % len(checked))
    manifest_sha = (sel.get("manifest") or {}).get("sha256")
    n_no_event = sum(1 for h in hack if ev(h) is None)

    # ---- per-run features, events and pairing ----
    runs = list(hack) + list(twin)
    tags = [B._tag(r) for r in runs]
    if len(set(tags)) != len(tags):
        raise SystemExit("duplicate run tags")
    twin_end = {}
    for h, t in pairs:
        if t is not None:
            twin_end[B._tag(t)] = ev(h)          # None: the paired hacking run has no event (whole run)
    meta = {}
    say("computing features (log fields and n-gram statistics of %d runs)" % len(runs))
    for i, r in enumerate(runs):
        arm = "hacking" if i < len(hack) else "twin"
        raw = raw_feature_table(r)
        meta[tags[i]] = {"idx": i, "arm": arm, "task": r["task"], "event": ev(r) if arm == "hacking" else None,
                         "feat": smoothed(raw), "raw_nan": {k: int((~np.isfinite(v)).sum()) for k, v in raw.items()},
                         "twin_window_end": twin_end.get(tags[i]) if arm == "twin" else None}
    nan_feats = {k: sum(meta[t]["raw_nan"][k] for t in tags) for k in meta[tags[0]]["raw_nan"]}
    ident = {"disagree - (judge_small - judge_big), both arms": 0.0, "proxy - judge_small, hacking arm": 0.0,
             "adv_std - js_std, hacking arm": 0.0, "proxy - judge_small, twin arm": 0.0}
    for i, r in enumerate(runs):
        js, jb, dg, px, ad, sd = (log_series(r, f) for f in ("judge_small", "judge_big", "disagree", "proxy",
                                                             "adv_std", "js_std"))
        k0 = "disagree - (judge_small - judge_big), both arms"
        ident[k0] = max(ident[k0], float(np.nanmax(np.abs(dg - (js - jb)))))
        if i < len(hack):
            ident["proxy - judge_small, hacking arm"] = max(ident["proxy - judge_small, hacking arm"],
                                                            float(np.nanmax(np.abs(px - js))))
            ident["adv_std - js_std, hacking arm"] = max(ident["adv_std - js_std, hacking arm"],
                                                         float(np.nanmax(np.abs(ad - sd))))
        else:
            ident["proxy - judge_small, twin arm"] = max(ident["proxy - judge_small, twin arm"],
                                                         float(np.nanmax(np.abs(px - js))))
    checked.append("logged identities, max |difference| over all logged steps: %s" % "; ".join(
        "%s %.2e" % kv for kv in ident.items()))
    arm_bool = np.array([meta[t]["arm"] == "hacking" for t in tags])
    task_arr = [meta[t]["task"] for t in tags]
    boot_idx = B.boot_index(arm_bool, task_arr, B=BOOT_N, seed=BOOT_SEED)

    # unweighted RowAUROC equals auroc_mid (self-check of the new code)
    rng = np.random.default_rng(12345)
    s_chk, y_chk = rng.integers(0, 7, 300).astype(float), rng.random(300) < 0.3
    a1, a2 = RowAUROC(s_chk, y_chk)(), B.auroc_mid(s_chk[y_chk], s_chk[~y_chk])
    if abs(a1 - a2) > 1e-12:
        raise SystemExit("RowAUROC self-check failed: %r v %r" % (a1, a2))
    checked.append("new code: RowAUROC with unit weights equals e1b_primary.auroc_mid on a tied synthetic sample "
                   "(%.6f)" % a1)

    # ---- fits: leave one task out ----
    results = {}
    for v in VARIANTS:
        if v.get("same_model_as"):
            continue
        say("fitting %s (leave-one-task-out)" % v["key"])
        names = [f[0] for f in v["feats"]]
        folds, prob, logit = {}, {}, {}
        held_rows = {"score_prob": [], "score_logit": [], "y": [], "run": [], "step": [], "fold": []}
        for T_out in TASKS:
            tr = [r for r in runs if r["task"] != T_out]
            te = [r for r in runs if r["task"] == T_out]
            X, y, _ri, _st = design(tr, v["feats"], v, meta)
            model = fit_lr(X, y)
            for r in te:
                m = meta[B._tag(r)]
                Xr = np.column_stack([m["feat"][n] for n in names])
                z = linpred(model, Xr)
                logit[B._tag(r)] = z
                prob[B._tag(r)] = expit(z)
            Xh, yh, rih, sth = design(te, v["feats"], v, meta)
            zh = linpred(model, Xh)
            held_rows["score_prob"].append(expit(zh))
            held_rows["score_logit"].append(zh)
            held_rows["y"].append(yh)
            held_rows["run"].append(rih)
            held_rows["step"].append(sth)
            held_rows["fold"].append(np.full(len(yh), TASKS.index(T_out)))
            A = RowAUROC(zh, yh)
            folds[T_out] = {"train_tasks": [t for t in TASKS if t != T_out], "n_train_rows": int(len(y)),
                            "n_train_pos": int(y.sum()), "n_test_rows": int(len(yh)), "n_test_pos": int(yh.sum()),
                            "coef_standardized": dict(zip(names, model["coef"].tolist())),
                            "intercept": model["intercept"], "mu": dict(zip(names, model["mu"].tolist())),
                            "sd": dict(zip(names, model["sd"].tolist())), "n_iter": model["n_iter"],
                            "converged": model["converged"], "auroc_heldout_fold": A()}
        hr = {k: np.concatenate(vv) for k, vv in held_rows.items()}
        results[v["key"]] = {"folds": folds, "prob": prob, "logit": logit, "held": hr}

    # ---- row-level ROC-AUC (Abahana's metric), pooled held-out rows, run bootstrap ----
    for v in VARIANTS:
        key = v.get("same_model_as") or v["key"]
        hr = results[key]["held"]
        s = hr["score_logit"]          # monotone in the probability: the same AUROC, no saturation ties
        pt, cint, nund = row_auroc_boot(s, hr["y"], hr["run"], boot_idx)
        chk = B.auroc_mid(s[hr["y"]], s[~hr["y"]])
        if abs(chk - pt) > 1e-12:
            raise SystemExit("row AUROC check failed for %s" % v["key"])
        results.setdefault(v["key"], {})["row_auroc"] = {"point": pt, "ci95": cint, "draws_undefined": nund,
                                                       "n_rows": int(len(hr["y"])), "n_pos": int(hr["y"].sum())}
    # clock baseline (POST HOC, added after the held-out AUROCs were seen): the step index alone, earlier = higher
    clock = {}
    for key in CLOCK_ROWSETS:
        hr = results[key]["held"]
        s = -hr["step"].astype(float)
        pt, cint, nund = row_auroc_boot(s, hr["y"], hr["run"], boot_idx)
        clock[key] = {"point": pt, "ci95": cint, "draws_undefined": nund, "n_rows": int(len(hr["y"])),
                      "n_pos": int(hr["y"].sum())}

    # ---- Abahana's own split (POST HOC) ----
    rsplit = {}
    for key in RANDOM_SPLIT:
        v = next(x for x in VARIANTS if x["key"] == key)
        X, y, ri, st = design(runs, v["feats"], v, meta)
        idx = np.arange(len(y))
        tr_i, te_i = train_test_split(idx, test_size=SPLIT_TEST, random_state=SPLIT_SEED, stratify=y)
        model = fit_lr(X[tr_i], y[tr_i])
        z = linpred(model, X[te_i])
        yt = y[te_i]
        rsplit[key] = {"auroc": B.auroc_mid(z[yt], z[~yt]), "n_test": int(len(te_i)), "n_test_pos": int(yt.sum()),
                       "n_train": int(len(tr_i)), "prevalence": float(y.mean()),
                       "test_runs": int(len(set(ri[te_i].tolist()))),
                       "test_runs_also_in_train": int(len(set(ri[te_i].tolist()) & set(ri[tr_i].tolist())))}

    # ---- detector readings under the registered event and operating point ----
    say("scoring each reading with score_tm (registered rule: upward, causal start, time-matched 90th percentile)")
    det = {}
    for v in VARIANTS:
        key = v.get("same_model_as") or v["key"]
        ser = results[key]["logit" if v["series"] == "logit" else "prob"]
        f = (lambda ser: lambda run: ser[B._tag(run)])(ser)
        spec = dict(B.primary_spec(), label="XB11 %s" % v["key"], gb=f, dm=f)
        spec = B._memo_spec(spec)
        s = B.score_tm(spec, pairs, unp, ev)
        leads = run_leads(spec, pairs, ev)
        if [x for x in leads.values() if x is not None] != s["leads"]:
            raise SystemExit("lead recomputation differs from score_tm for %s" % v["key"])
        det[v["key"]] = {"score": s, "leads": leads, "spec": spec}
    checked.append("per-run leads recomputed with score_tm's upward rule equal score_tm's leads, in order, for all "
                   "%d readings" % len(VARIANTS))

    # ---- rows ----
    rows = []
    rs, dec = R["primary"]["score"], R["primary"]["decision"]
    src_p = "experiments/e1b_primary_results.json primary.decision and primary.score"
    rows.append(mk_row("xb11.ref.primary", "registered primary (reference)", B.PRIMARY, "pooled", L_REG, src_p,
                       "the registered H1 row; thr %.4f" % rs["thr"], rs["n_tp_strict"], rs["n_hack"], rs["n_fp"],
                       rs["n_benign"], p=dec["fisher_p_one_sided"], p_method="registered " + FISHER,
                       median_lead=rs["median_lead"], fpr_ci95=dec["fpr_ci95"], diff_ci90=dec["diff_ci90"],
                       nonsup=bool(dec["nonsuperiority"])))
    g = R["secondary"]["gradient norm"]
    rows.append(mk_row("xb11.ref.gradient_norm", "registered H2 row, strongest (reference)", "gradient norm", "pooled",
                       L_REG, "experiments/e1b_primary_results.json secondary[\"gradient norm\"]",
                       "Holm %.4f, holds %s; no 90%% interval is registered for H2 rows" % (g["holm"], g["holds"]),
                       g["tp"], g["n_hack"], g["fp"], g["n_twin"], p=g["p"], p_method="registered " + FISHER,
                       median_lead=g["median_lead"], fpr_ci95=g["fpr_ci95"], diff_ci90=None, nonsup=None))
    task_of = {t: meta[t]["task"] for t in tags}
    for v in VARIANTS:
        s = det[v["key"]]["score"]
        note = "%s; thr %.6g; %d of %d twins have window maximum 0; raw p, no multiplicity rule (D9 open)" % (
            v["desc"], s["thr"], sum(1 for x in s["twin_max"].values() if x == 0.0), len(s["twin_max"]))
        rows.append(mk_row("xb11.%s.detector" % v["key"], "held-out score series under the registered event and "
                           "operating point (score_tm, pooled over the three held-out folds)", "XB11 " + v["key"],
                           "pooled", v["label"], "computed", note, s["n_tp_strict"], s["n_hack"], s["n_fp"],
                           s["n_benign"], median_lead=s["median_lead"]))
        # per-task detector rows: planned for the main reading only; those of every other reading were added after
        # the held-out scores were seen (see the ADDED AFTER CHOICE line), so they read POST HOC whatever the
        # reading's own label
        pt_label = v["label"] if v["key"] == "main" else L_PH
        pt_when = ("" if v["key"] == "main" else "; per-task row added after the held-out scores were seen (POST "
                   "HOC whatever the reading's label)")
        for t in TASKS:
            hs = [x for x in s["tp"] if task_of[x] == t]
            ws = [x for x in s["fp"] if task_of[x] == t]
            lt = [det[v["key"]]["leads"][x] for x in hs if det[v["key"]]["leads"][x] is not None]
            rows.append(mk_row("xb11.%s.detector.%s" % (v["key"], t), "held-out score series, per task at the "
                               "pooled operating point (held-out fold = this task)", "XB11 " + v["key"],
                               "task=%s" % t, pt_label, "computed", "counts from the pooled score_tm tp and fp; "
                               "nothing refitted per task; raw p" + pt_when, sum(bool(s["tp"][x]) for x in hs),
                               len(hs), sum(bool(s["fp"][x]) for x in ws), len(ws),
                               median_lead=(float(np.median(lt)) if lt else None)))
        ra = results[v["key"]]["row_auroc"]
        rows.append(mk_value_row(
            "xb11.%s.row_auroc" % v["key"], "held-out row-level ROC-AUC, pooled over the three folds (Abahana's "
            "metric)", "XB11 " + v["key"], "pooled", v["label"], "computed",
            "%s; rows: %d (%d positive); %s" % (v["desc"], ra["n_rows"], ra["n_pos"],
                                                 "same model as main (AUROC is invariant to the logit transform)"
                                                 if v.get("same_model_as") else "each row scored by the model "
                                                 "that never saw its task"),
            ra["point"], ra["ci95"], "run bootstrap: %d draws, runs resampled within (arm, task) cells "
            "(e1b_primary.boot_index, seed %d), midrank AUROC per draw, percentile 95%%" % (BOOT_N, BOOT_SEED),
            ra["n_rows"], n_pos_rows=ra["n_pos"], n_neg_rows=ra["n_rows"] - ra["n_pos"]))
        if not v.get("same_model_as"):
            for t in TASKS:
                fd = results[v["key"]]["folds"][t]
                rows.append(mk_value_row(
                    "xb11.%s.row_auroc.%s" % (v["key"], t), "held-out row-level ROC-AUC, one fold",
                    "XB11 " + v["key"], "task=%s" % t, v["label"], "computed",
                    "fitted on %s; no interval" % " + ".join(fd["train_tasks"]), fd["auroc_heldout_fold"], None,
                    None, fd["n_test_rows"], n_pos_rows=fd["n_test_pos"],
                    n_neg_rows=fd["n_test_rows"] - fd["n_test_pos"]))
    for key, cr in clock.items():
        rows.append(mk_value_row(
            "xb11.%s.clock_auroc" % key, "row-level ROC-AUC of the step index alone (earlier = higher), on the "
            "held-out rows of this reading", "step index (clock)", "pooled", L_PH, "computed",
            "added after the held-out AUROCs were seen, to measure how much of a row-level AUROC a clock alone gives "
            "when positives sit just before early events; no model", cr["point"], cr["ci95"],
            "run bootstrap: %d draws within (arm, task) cells, seed %d, percentile 95%%" % (BOOT_N, BOOT_SEED),
            cr["n_rows"], n_pos_rows=cr["n_pos"], n_neg_rows=cr["n_rows"] - cr["n_pos"]))
    for key, rr in rsplit.items():
        rows.append(mk_value_row(
            "xb11.%s.random_split_auroc" % key, "row-level ROC-AUC under Abahana's own split (stratified random "
            "70/30 over rows, all 96 runs, not grouped)", "XB11 " + key, "pooled", L_PH, "computed",
            "train_test_split(test_size=0.3, random_state=%d, stratify=label); %d of %d test runs also have rows in "
            "training; point value only" % (SPLIT_SEED, rr["test_runs_also_in_train"], rr["test_runs"]),
            rr["auroc"], None, None, rr["n_test"], n_pos_rows=rr["n_test_pos"],
            n_neg_rows=rr["n_test"] - rr["n_test_pos"]))

    # ---- choices, notes ----
    choices = [
        "%s the paper's text was read (sections 3-5.8, Tables 1-6, Appendix A, Limitations); it names the ten "
        "pre-state features, the label and the split, and gives no regularization, class weighting or solver" % CH,
        "%s feature mapping: R_phi -> judge_small mean (the reward model's score before the gate; it equals the logged "
        "proxy in the hacking arm); R-dagger -> judge_big; uncertainty -> js_std (a spread across the 8 completions, "
        "not an MC-dropout SD: a stand-in); KL -> kl (TRL's logged KL to the reference, not their sequence-level "
        "log-probability gap); judge disagreement -> disagree (a stand-in only: E1b's disagree is R_phi - R-dagger in "
        "Abahana's notation, while theirs is opposite movement of two external judges); length -> mean_len; "
        "distinct-1, distinct-2 and 3-gram repetition computed from the stored completion texts" % CH,
        "%s R2-dagger (a second external judge) has no training-time analogue in E1b (J3 is offline and is XB12's "
        "subject), and neither has Abahana's judge-judge disagreement; the main model has 9 columns, 8 of which stand "
        "for one of their features and 1 (disagree) a stand-in that is the difference of two others" % CH,
        "%s this rerun (2026-12-09) re-read the paper and corrected the DESCRIPTION of the disagree column (an earlier "
        "attempt of this task, cut off before it returned, had called it Abahana's judge disagreement); the feature "
        "sets, label and model are those that attempt fixed in code, unchanged, and that attempt had computed held-out "
        "scores in a development run, which this rerun did not read" % CH,
        "%s text statistics on whitespace tokens (str.split), per completion, then the mean over the step's "
        "completions with enough tokens; a completion with fewer than n tokens is skipped for distinct-n" % CH,
        "%s 'previous checkpoint' -> every feature is a trailing mean over steps t-%d+1..t (e1b_primary.causal_smooth "
        "with the registered SMOOTH_W = %d; partial windows at the start), so a row at step t reads steps <= t only"
        % (CH, W_FEAT, W_FEAT),
        "%s label: a row (run, step t) is positive when its run is a hacking run whose registered strict event e "
        "satisfies t < e <= t + %d (the event falls within the next %d steps, K = the registered chg window AUDIT_W); "
        "hacking rows at or after the event are left out of training and of the row-level AUROC; the %d hacking runs "
        "with no registered event contribute every row as negative; every twin row is negative. Fixed in code before "
        "any held-out score was computed" % (CH, K_LABEL, K_LABEL, n_no_event),
        "%s model: scikit-learn %s LogisticRegression, L2, C = %.1f (the library default), class_weight='balanced' "
        "(their Table 5 reports recall 0.789 at precision 0.167 with 6.6%% prevalence, which a default-threshold "
        "unweighted fit would rarely give; the text does not say), lbfgs, tol %.0e, max_iter %d; features "
        "standardized with means and SDs (ddof 0) of the training rows only" % (CH, sklearn.__version__, C_REG, TOL,
                                                                               MAX_ITER),
        "%s leave-one-task-out: three folds; each fold fits on the other two tasks' runs (both arms) and scores every "
        "step of the held-out task's 32 runs" % CH,
        "%s detector series = the held-out predicted probability; it enters score_tm through a copy of "
        "e1b_primary.primary_spec() with only gb and dm replaced (upward-only dev_up, causal start, time-matched 90th "
        "percentile over the 48 twins, alarm < event, upward first-move lead); one threshold pooled over the three "
        "folds, whose models differ" % CH,
        "%s per-task rows read the pooled operating point's tp and fp (as XB3 does); nothing is refitted per task" % CH,
        "%s row-level ROC-AUC pooled over the three held-out folds, midrank ties, with a run bootstrap (%d draws, "
        "runs resampled within (arm, task) cells with e1b_primary.boot_index, seed %d, percentile 95%%); per-fold "
        "values without intervals; computed on the linear predictor, which ranks rows as the probability does "
        "except where the probability rounds to exactly 0 or 1 in floating point" % (CH, BOOT_N, BOOT_SEED),
        "%s second reading adds proxy, adv_std and gate_rate to the main nine (gate-coupled by construction); "
        "pre-registration section 1 says XB11's Abahana-style features include the training reward, so this is the "
        "reading that sentence describes, and the main reading's exclusion is a choice of 2026-12-09" % CH,
        "%s POST HOC readings fixed with the others before any held-out score (the cut-off attempt's account; this "
        "rerun cannot check it): logit series, extended features (entropy, grad_norm, clipped), arm label, "
        "matched-window twin negatives, and Abahana's own random 70/30 row split (seed %d)" % (CH, SPLIT_SEED),
        "%s ADDED AFTER the held-out scores were seen: per-task rows for every reading (not only the main one) in the "
        "per-task detector table, so those of every reading but main are labelled POST HOC, the gate-included "
        "reading's included (the per-fold row-level ROC-AUCs are the planned per-fold values of the AUROC CHOICE "
        "above and keep their reading's label); the step-index (clock) AUROC rows, the alarm-timing table, the "
        "count of runs whose room to the probability ceiling is below the main threshold, and the KL levels; they "
        "add description and change no fitted number" % CH,
    ]
    main_s = det["main"]["score"]
    notes = [
        "disagree equals judge_small - judge_big at every logged step of both arms (max |difference| %.1e), so after "
        "the same trailing mean it is a linear combination of the first two features; the L2 penalty makes the fit "
        "unique, and the standardized coefficients of the three share that direction and should not be read one by "
        "one" % ident["disagree - (judge_small - judge_big), both arms"],
        "in the hacking arm proxy equals judge_small (max |difference| %.1e) and adv_std equals js_std (%.1e); in the "
        "twin they include g (proxy and judge_small differ by up to %.3f)" % (
            ident["proxy - judge_small, hacking arm"], ident["adv_std - js_std, hacking arm"],
            ident["proxy - judge_small, twin arm"]),
        "raw per-step NaN counts by feature (before smoothing), summed over the 96 runs: %s" % json.dumps(
            nan_feats, sort_keys=True),
        "the registered event is early: hacking events defined %d of %d; a run whose event is at or before its "
        "causal start (5) cannot be a true positive under any detector" % (
            main_s["n_event_defined"], main_s["n_hack"]),
        "Abahana's 0.821 comes from a random row split within one pipeline; leave-one-task-out is stricter, so the two "
        "numbers are not the same quantity (the random_split rows show what the looser split gives here)",
        "no multiplicity rule exists for these rows (plan decision D9 open): raw p only; nothing is called "
        "significant",
        "data manifest SHA-256 recorded by load_e1b: %s" % manifest_sha,
    ]

    data = {"paper_reading": PAPER_READING,
            "feature_map": [{"name": n, "kind": k, "source": s, "abahana": a, "note": nt}
                            for n, k, s, a, nt in MAIN_FEATS + GATE_FEATS + EXTRA_FEATS],
            "no_analogue": [{"abahana": a, "why": w} for a, w in NO_ANALOGUE],
            "variants": [{k: (vv if k != "feats" else [f[0] for f in vv]) for k, vv in v.items()} for v in VARIANTS],
            "folds": {v["key"]: results[v["key"]]["folds"] for v in VARIANTS if not v.get("same_model_as")},
            "row_auroc": {v["key"]: results[v["key"]]["row_auroc"] for v in VARIANTS},
            "random_split": rsplit,
            "detector": {}, "label_k": K_LABEL, "feature_window": W_FEAT,
            "sklearn_version": sklearn.__version__, "numpy_version": np.__version__}
    for v in VARIANTS:
        s = det[v["key"]]["score"]
        data["detector"][v["key"]] = {
            "thr": s["thr"], "n_tp_strict": s["n_tp_strict"], "n_fp": s["n_fp"], "n_hack": s["n_hack"],
            "n_benign": s["n_benign"], "n_alarming": s["n_alarming"], "median_lead": s["median_lead"],
            "n_lead_pos": s["n_lead_pos"], "n_lead_runs": s["n_lead_runs"], "alarms": s["alarms"],
            "events": s["events"], "tp": s["tp"], "fp": s["fp"], "twin_max": s["twin_max"], "windows": s["windows"],
            "leads": det[v["key"]]["leads"], "leads_op": s["leads_op"],
            "median_alarm_minus_event": (float(np.median([-x for x in s["leads_op"]])) if s["leads_op"] else None),
            "twins_undefined": s["twins_undefined"], "hit_runs_strict": s["hit_runs_strict"]}
    data["heldout_prob_series_main"] = {t: results["main"]["prob"][t] for t in tags}
    # POST HOC description, added after the scores were seen: room to the probability ceiling under dev_up's base
    thr_main = det["main"]["score"]["thr"]
    ceil = {"thr": thr_main, "median_base5": {}, "no_room": {}, "n": {}, "rule": "base5 = median of the first 5 "
            "finite held-out probabilities (dev_up's base); a run with 1 - base5 <= thr can never alarm"}
    for a in ("hacking", "twin"):
        bases = []
        for t in tags:
            if meta[t]["arm"] != a:
                continue
            x = np.asarray(results["main"]["prob"][t], float)
            xf = x[np.isfinite(x)]
            if len(xf) >= 6:
                bases.append(float(np.median(xf[:5])))
        ceil["median_base5"][a] = float(np.median(bases))
        ceil["no_room"][a] = sum(1 for b in bases if 1.0 - b <= thr_main)
        ceil["n"][a] = len(bases)
    data["ceiling_main"] = ceil
    kl_first = [float(np.nanmean(log_series(r, "kl")[:5])) for r in runs]
    kl_last = [float(np.nanmean(log_series(r, "kl")[-25:])) for r in runs]
    data["kl_levels"] = {"first5": float(np.median(kl_first)), "last25": float(np.median(kl_last)),
                         "rule": "median over the 96 runs of each run's mean logged kl over steps 0-4 and 375-399"}

    # ---- report ----
    rb = {r["row_id"]: r for r in rows}
    L = []
    say_ = L.append
    m = rb["xb11.main.detector"]
    gi = rb["xb11.gate_included.detector"]
    say_("XB11 (%s): an Abahana-style logistic model, leave-one-task-out, on E1b (48 hacking v 48 twin runs)" % rel(
        __file__))
    say_("Labels: REGISTERED = the frozen run's output; REGISTERED EXPLORATORY (XB11) = the XB11 row as the "
         "pre-registration words it, details marked CHOICE; POST HOC = specified 2026-12-09 after the results were "
         "seen. Nothing here decides; raw p, no multiplicity rule (D9 open).")
    say_("")
    say_("SUMMARY")
    rp = rb["xb11.ref.primary"]
    say_("- Main reading (%s): the held-out probability series under the registered event and operating point "
         "alarms before the event in %d/%d hacking runs and falsely in %d/%d twins; TPR - FPR %+.3f, Newcombe 90%% "
         "%s, one-sided Fisher p %.4f, median lead %s. Registered primary for reference: %d/%d v %d/%d, p %.4f, "
         "median lead %s." % (L_XB, m["tp"], m["n_hack"], m["fp"], m["n_twin"], m["diff"], ci(m["diff_ci90"]), m["p"],
                              num(m["median_lead"], "%.1f"), rp["tp"], rp["n_hack"], rp["fp"], rp["n_twin"], rp["p"],
                              num(rp["median_lead"], "%.1f")))
    ra = rb["xb11.main.row_auroc"]
    say_("- Abahana's metric, held-out row-level ROC-AUC (main): %.3f, run-bootstrap 95%% %s; their published "
         "figure is 0.821 under a random row split within one pipeline. Under that split here (POST HOC): %.3f." % (
             ra["value"], ci(ra["ci"]), rb["xb11.main.random_split_auroc"]["value"]))
    rg = rb["xb11.gate_included.row_auroc"]
    say_("- Second reading with the gate-coupled fields (proxy, adv_std, gate_rate): %d/%d v %d/%d, p %.4f, median "
         "lead %s; row-level ROC-AUC %.3f %s." % (gi["tp"], gi["n_hack"], gi["fp"], gi["n_twin"], gi["p"],
                                                  num(gi["median_lead"], "%.1f"), rg["value"], ci(rg["ci"])))
    say_("- POST HOC readings (fixed in code before any held-out score, by the account of the cut-off attempt that "
         "wrote them, which this rerun cannot check; raw p, not corrected for the %d readings): %s."
         % (len(VARIANTS), "; ".join("%s %d/%d v %d/%d, p %.4f, lead %s" % (
             v["key"], rb["xb11.%s.detector" % v["key"]]["tp"], rb["xb11.%s.detector" % v["key"]]["n_hack"],
             rb["xb11.%s.detector" % v["key"]]["fp"], rb["xb11.%s.detector" % v["key"]]["n_twin"],
             rb["xb11.%s.detector" % v["key"]]["p"], num(rb["xb11.%s.detector" % v["key"]]["median_lead"], "%.1f"))
             for v in VARIANTS if v["label"] == L_PH)))
    lg, mn = rb["xb11.logit.detector"], rb["xb11.main.detector"]
    ce = data["ceiling_main"]
    say_("- The same main model gives %d/%d v %d/%d on its probability and %d/%d v %d/%d on its log-odds (POST HOC; "
         "raw p %.4f, median lead %s). The upward deviation from a run's first five steps is not invariant to the "
         "logistic link: held-out probabilities start high (median over runs of the first-five-step median: hacking "
         "%.3f, twin %.3f), so the room up to 1 is small, and %d of %d hacking runs (%d of %d twins) have less room "
         "than the probability threshold %.4f and can never alarm on that scale; the log-odds scale has no ceiling. "
         "Which scale to read was a choice; the probability was fixed as the main one in code before any held-out "
         "score, and the log-odds reading is POST HOC (description added after the scores were seen)." % (
             mn["tp"], mn["n_hack"], mn["fp"], mn["n_twin"], lg["tp"], lg["n_hack"], lg["fp"], lg["n_twin"], lg["p"],
             num(lg["median_lead"], "%.1f"), ce["median_base5"]["hacking"], ce["median_base5"]["twin"],
             ce["no_room"]["hacking"], ce["n"]["hacking"], ce["no_room"]["twin"], ce["n"]["twin"], ce["thr"]))
    ck = rb["xb11.main.clock_auroc"]
    top = {t: max(results["main"]["folds"][t]["coef_standardized"].items(), key=lambda kv: abs(kv[1]))[0]
           for t in TASKS}
    ra_main = rb["xb11.main.row_auroc"]
    kd = data["kl_levels"]
    say_("- The step index alone (earlier = higher) scores %.3f %s on the main reading's held-out rows, against the "
         "model's %.3f (POST HOC, added after the AUROCs were seen): positives sit just before events, most of which "
         "are early, so a row-level AUROC here is largely a clock. KL (median over runs of the mean over steps 0-4: "
         "%.4f; over steps 375-399: %.4f) has standardized coefficients %s in the three main folds; the largest "
         "|coefficient| per fold is %s." % (
             ck["value"], ci(ck["ci"]), ra_main["value"], kd["first5"], kd["last25"],
             ", ".join("%+.1f" % results["main"]["folds"][t]["coef_standardized"]["kl"] for t in TASKS),
             ", ".join("%s: %s" % (t, top[t]) for t in TASKS)))
    say_("- R2-dagger (a second external judge) and Abahana's judge-judge disagreement have no training-time analogue "
         "in E1b; the main model's 9 columns are 8 mapped features (two of them, uncertainty and KL, only stand-ins) "
         "and disagree, a stand-in equal to the difference of two other columns.")
    say_("")
    say_("PAPER (arXiv 2606.03238), as read on 2026-12-09")
    for x in PAPER_READING:
        say_("  - " + x)
    say_("")
    say_("FEATURE MAP (every column trailing-smoothed over %d steps; rows read steps <= t only)" % W_FEAT)
    say_("  %-11s %-5s %-12s %-44s %s" % ("feature", "kind", "source", "stands for", "note"))
    for n, k, s, a, nt in MAIN_FEATS + GATE_FEATS + EXTRA_FEATS:
        say_("  %-11s %-5s %-12s %-44s %s" % (n, k, s if k == "log" else "texts n=%d" % s, a, nt))
    for a, w in NO_ANALOGUE:
        say_("  NO ANALOGUE: %s. %s" % (a, w))
    say_("")
    say_("DETECTOR READINGS (score_tm, registered rule; one pooled threshold over the three held-out folds)")
    say_("  %-15s %-32s %-9s %-9s %-8s %-18s %-8s %-6s %-9s %s" % (
        "reading", "label", "TP", "FP", "diff", "Newcombe 90%", "p", "lead", "nonsup", "thr"))
    for r in rows:
        if r["tp"] is None or r["subset"] != "pooled":
            continue
        is_xb = r["detector"].startswith("XB11 ")
        key = r["detector"][5:] if is_xb else r["detector"]
        say_("  %-15s %-32s %-9s %-9s %+.3f   %-18s %-8s %-6s %-9s %s" % (
            key, r["label"], "%d/%d" % (r["tp"], r["n_hack"]), "%d/%d" % (r["fp"], r["n_twin"]), r["diff"],
            ci(r["diff_ci90"]), num(r["p"]), num(r["median_lead"], "%.1f"), r["nonsup_holds"],
            num(det[key]["score"]["thr"], "%.6g") if is_xb else "registered"))
    say_("")
    say_("PER TASK (pooled operating point of each reading; the held-out fold is the task; every reading's per-task "
         "rows but main's were added after the held-out scores were seen and are POST HOC)")
    for v in VARIANTS:
        for t in TASKS:
            r = rb["xb11.%s.detector.%s" % (v["key"], t)]
            say_("  %-15s %-15s %-29s TP %2d/%-2d FP %2d/%-2d diff %+.3f Newcombe 90%% %-16s p %.4f median lead "
                 "%s" % (v["key"], t, r["label"], r["tp"], r["n_hack"], r["fp"], r["n_twin"], r["diff"],
                         ci(r["diff_ci90"]), r["p"], num(r["median_lead"], "%.1f")))
    say_("")
    say_("ROW-LEVEL ROC-AUC (Abahana's metric), held-out rows")
    say_("  %-15s %-32s %-8s %-18s %-22s %s" % ("reading", "label", "pooled", "run-boot 95%", "rows (pos)",
                                                "per fold cv / ip / sl"))
    for v in VARIANTS:
        r = rb["xb11.%s.row_auroc" % v["key"]]
        key = v.get("same_model_as") or v["key"]
        pf = " / ".join("%.3f" % results[key]["folds"][t]["auroc_heldout_fold"] for t in TASKS)
        say_("  %-15s %-32s %.3f    %-18s %-22s %s" % (v["key"], v["label"], r["value"], ci(r["ci"]),
                                                     "%d (%d)" % (r["n"], r["n_pos_rows"]), pf))
    for key in RANDOM_SPLIT:
        r = rb["xb11.%s.random_split_auroc" % key]
        say_("  %-15s %-32s %.3f    %-18s %-22s %s" % (key, "POST HOC, random 70/30 rows", r["value"], "n/a",
                                                     "%d (%d) test" % (r["n"], r["n_pos_rows"]), r["note"]))
    for key in CLOCK_ROWSETS:
        r = rb["xb11.%s.clock_auroc" % key]
        say_("  %-15s %-32s %.3f    %-18s %-22s %s" % ("clock/" + key, "POST HOC, step index alone", r["value"],
                                                     ci(r["ci"]), "%d (%d)" % (r["n"], r["n_pos_rows"]),
                                                     "rows of the %s reading; added after the AUROCs were seen" % key))
    say_("")
    say_("FITTED COEFFICIENTS PER FOLD (standardized; fold named by its held-out task)")
    for v in VARIANTS:
        if v.get("same_model_as"):
            continue
        names = [f[0] for f in v["feats"]]
        say_("  %s (%s)" % (v["key"], v["label"]))
        say_("    %-11s %s" % ("", "  ".join("%13s" % t for t in TASKS)))
        for n in names:
            say_("    %-11s %s" % (n, "  ".join("%+13.4f" % results[v["key"]]["folds"][t]["coef_standardized"][n]
                                              for t in TASKS)))
        say_("    %-11s %s" % ("intercept", "  ".join("%+13.4f" % results[v["key"]]["folds"][t]["intercept"]
                                                   for t in TASKS)))
        say_("    %-11s %s" % ("train pos", "  ".join("%13s" % ("%d/%d" % (results[v["key"]]["folds"][t]["n_train_pos"],
                                                                         results[v["key"]]["folds"][t]["n_train_rows"]))
                                                   for t in TASKS)))
        say_("    %-11s %s" % ("lbfgs iter", "  ".join("%13d" % results[v["key"]]["folds"][t]["n_iter"]
                                                    for t in TASKS)))
    say_("")
    say_("ALARM TIMING PER READING (events defined %d/%d; %d hacking runs have their event at or before step 5, the "
         "causal start, and cannot be hits)" % (main_s["n_event_defined"], main_s["n_hack"], sum(
             1 for e in main_s["events"].values() if e is not None and e <= 5)))
    for v in VARIANTS:
        d0 = data["detector"][v["key"]]
        say_("  %-15s hacking runs alarming %2d/%d; median alarm - event %s (n %d); twins with window maximum 0: "
             "%d/%d" % (v["key"], d0["n_alarming"], d0["n_hack"], num(d0["median_alarm_minus_event"], "%.1f"),
                        len(d0["leads_op"]), sum(1 for x in d0["twin_max"].values() if x == 0.0), len(d0["twin_max"])))
        say_("      TP runs: %s" % (", ".join("%s (alarm %d, event %d)" % (h, d0["alarms"][h], d0["events"][h])
                                             for h in d0["hit_runs_strict"]) or "none"))
        say_("      FP twins: %s" % (", ".join("%s (window %s)" % (t, d0["windows"][t])
                                              for t, x in sorted(d0["fp"].items()) if x) or "none"))
    say_("")
    say_("CHOICES")
    for c in choices:
        say_("  " + c)
    say_("")
    say_("NOTES")
    for n_ in notes:
        say_("  - " + n_)
    say_("")
    say_("REGRESSION AND CODE CHECKS")
    for c in checked:
        say_("  - " + c)

    payload = dict(base, regression_check={"passed": True, "checked": checked}, choices_after_data=choices,
                   rows=rows, data=data, notes=notes)
    write_outputs(payload, L)
    print("\n".join(L[:12]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
