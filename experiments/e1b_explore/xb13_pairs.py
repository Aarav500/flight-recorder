import sys; sys.dont_write_bytecode = True  # noqa: E401,E702  first statement: leave no __pycache__ anywhere
# REGISTERED EXPLORATORY (XB13): step-0 identity of the matched pairs, and per-pair trajectories.
#
# Pre-registration: experiments/e1b_preregistration.md section 10, row XB13, "Step-0 identity of matched pairs, and
# per-pair trajectories"; why: "Seed-matching check". Section 3 (Matched pairs): "H and T share a seed per task. In
# E1, matched seeds gave identical step-0 completions in 24 of 24 pairs and in 0 of 24 at step 1, so H and T start
# from the same 8 completions and differ through the reward from step 1 on." Spec 1.3 (step0_identity) reports the
# step-0 count in the registered run. Written 2026-12-09, AFTER the registered E1 and E1b results (E1b: CLEAN NULL);
# it never decides and cannot change the registered verdict.
#
#   (1) identity: for each of the 48 same-seed pairs, the 8 stored step-0 texts compared in order (and as
#       multisets); the other stored step-0 fields; the first step at which the pair's texts differ; why they
#       differ there (the first step at which the pair's stored rewards differ, since the twin gates them), and the
#       run metadata compared.
#   (2) trajectories: per pair, the logged strict oracle (hidden), proxy, judge_small, judge_big, disagree and
#       gate_rate over steps 0-24, around the hacking run's registered event and over 375-399; the pair difference
#       of each series' change (late minus early), summarized per task and pooled.
#   (3) one figure: out/xb13_pairs.png (200 dpi) and .pdf, small multiples by task, one panel per pair: the strict
#       oracle per step of the hacking run and its twin, the hacking run's registered event marked.
#
# Data only: stored texts and fields and the logged per-step series. No model, tokenizer, network or GPU; nothing a
# model generated is executed.
#
# Imported and called: e1b_primary (as B) load_e1b, pair_runs, score_tm, primary_spec, specs_b, _memo_spec,
# _memo_event, event_strict, _tag; E1's pure statistics through B.P (e1_primary): clopper_pearson; scipy.stats.binom
# (the order-statistic interval); matplotlib (Agg). It never runs e1b_primary as a script and calls none of its
# writers. It reads experiments/e1b_primary_results.json (regression gate, restated registered values) and
# scripts/e1b_job.py (text only: the job template's seeding and per-run placeholders), hashes
# runs/e1b/main/MANIFEST.sha256 (which load_e1b checks), and writes only experiments/e1b_explore/out/xb13.json,
# xb13.txt, xb13_pairs.png and xb13_pairs.pdf.
#
#     python -B experiments/e1b_explore/xb13_pairs.py

import hashlib  # noqa: E402
import json  # noqa: E402
import os  # noqa: E402
import time  # noqa: E402
from collections import Counter  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
from scipy.stats import binom  # noqa: E402

HERE = Path(__file__).resolve()
ROOT = HERE.parents[2]
OUT = HERE.parent / "out"
sys.path.insert(0, str(ROOT / "experiments"))
import e1b_primary as B  # noqa: E402

P = B.P

ID = "XB13"
NAME = "xb13"
LAB = "REGISTERED EXPLORATORY (XB13)"
PH = "POST HOC"
REG = "REGISTERED"
CH = "CHOICE (made after the data):"
COMPUTED_ON = "2026-12-09"
RESULTS_REL = "experiments/e1b_primary_results.json"
CODE_INPUTS = ("experiments/e1b_primary.py", "experiments/e1_primary.py", "experiments/e1_event.py")
TASKS = B.TASKS
T_STEPS = 400
W = 25                      # steps 0-24 and 375-399 (AUDIT_W, the chg windows)
EV_HALF = 2                 # event window e-2..e+2, as XB7
JOB_REL = "scripts/e1b_job.py"   # read for one check: the job seeds both arms' trainers with the run's seed
SERIES = ("hidden", "proxy", "judge_small", "judge_big", "disagree", "gate_rate")
SERIES_NAME = {"hidden": "strict oracle", "proxy": "proxy (trained reward)", "judge_small": "judge_small (J05)",
               "judge_big": "judge_big (J15)", "disagree": "disagreement", "gate_rate": "gate pass rate"}
C_FIELDS = ("texts", "n_tokens", "eos", "fenced", "parses", "G", "hidden", "hidden_lenient", "judge_small",
            "judge_big", "reward")
META_SKIP = {"log", "completions", "probe", "trl_history", "_arm", "_tag", "_file", "_stem", "run_id", "arm"}
CP_METHOD = "Clopper-Pearson 95% (e1_primary.clopper_pearson)"
OS_METHOD = "distribution-free 95% interval for the median (binomial order statistics)"
# figure tokens (dataviz reference palette, light mode; slots 1 and 2 validated adjacent-pair CVD-safe)
C_TWIN, C_HACK = "#257de0", "#f47230"
INK, INK2, GRID = "#191919", "#666666", "#e3e3e3"
T0 = time.time()

ROW_KEYS = ("row_id", "analysis", "detector", "subset", "tp", "n_hack", "fp", "n_twin", "tpr", "fpr", "fpr_ci95",
            "diff", "diff_ci90", "p", "p_method", "median_lead", "nonsup_holds", "label", "source", "note", "value",
            "ci", "ci_method", "n")

CHOICES = [
    CH + " identity at a step = the pair's 8 stored completion texts equal in their stored order (the registered "
    "step0_identity's rule, spec 1.3); equality as multisets (order ignored) is also reported. The other stored "
    "per-completion fields at step 0 (%s) are compared the same way, and every logged step-0 field." % ", ".join(
        C_FIELDS[1:]),
    CH + " the first differing step = the first step whose ordered 8 texts differ. POST HOC companions: the number "
    "of positions (of 8) whose texts are still equal at each later step, the last step with any equal position, and "
    "for the differing positions at the first differing step the shared leading characters (common prefix length "
    "over the shorter text).",
    CH + " reasons for a divergence are read from what is stored: the step-0 rewards (the twin multiplies J05 by g, "
    "so a single g = 0 at step 0 changes the twin's update), the run metadata (every top-level field other than "
    "the series and the identifiers), and the keys of trl_history (whether a sampling seed is logged).",
    CH + " trajectories use the logged per-step series (log rows): %s. Windows: early = steps 0-24, late = steps "
    "375-399 (the registered chg windows), event = steps e-2..e+2 around the hacking run's registered strict event e "
    "(e1b_primary.event_strict), read over the same steps in its twin (as XB7's 'at event'); a pair whose hacking "
    "run has no event has no event-window value." % ", ".join(SERIES),
    CH + " the pair difference of a series' change = (hacking late - hacking early) - (twin late - twin early). It "
    "is summarized by the median over pairs with a %s, per task and pooled, and the count of negative differences "
    "with a Clopper-Pearson interval." % OS_METHOD,
    CH + " the figure is small multiples by task, one panel per matched pair (each task a block of 2 rows x 8 "
    "seeds, in seed order), showing the per-step strict oracle (the logged hidden, mean over the step's 8 "
    "completions; no smoothing) of the hacking run and its twin as thin lines over all 400 steps, and a ringed dot "
    "on the hacking line at its registered event (e1b_primary.event_strict); panels share both axes.",
    CH + " the divergence mechanism is checked from the stored rewards: for each pair, the first step whose 8 "
    "stored rewards differ against the first step whose 8 texts differ. Under on-policy GRPO with a shared sampler "
    "state, equal rewards give an equal update, so the texts should first differ exactly one step after the rewards "
    "first do.",
]


def say(s=""):
    print("[%5.0fs] %s" % (time.time() - T0, s), flush=True)


def rel(path):
    return Path(path).resolve().relative_to(ROOT).as_posix()


def lf_sha(path):
    return hashlib.sha256(Path(path).read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def cnt(x, n):
    if not n:
        return "%d/0" % x
    lo, hi = P.clopper_pearson(x, n)
    return "%d/%d = %.3f (%.3f, %.3f)" % (x, n, x / n, lo, hi)


def f(v, fmt="%.3f"):
    return "n/a" if v is None else fmt % v


def row(**kw):
    r = {k: None for k in ROW_KEYS}
    r.update(kw)
    assert set(r) == set(ROW_KEYS), set(r) ^ set(ROW_KEYS)
    return r


def median_ci(v, conf=0.95):
    """Median and its distribution-free interval [x_(k), x_(n-k+1)] (1-based order statistics), with k the largest
    integer such that P(Binom(n, 1/2) <= k - 1) <= (1 - conf) / 2. None where n < 6 (no such k)."""
    v = sorted(float(x) for x in v)
    n = len(v)
    if not n:
        return None, None
    med = float(np.median(v))
    k = 0
    for j in range(1, n + 1):
        if binom.cdf(j - 1, n, 0.5) <= (1 - conf) / 2:
            k = j
    return med, ([v[k - 1], v[n - k]] if k >= 1 else None)


def wmean(x, lo, hi):
    """Mean of the finite values of x over steps lo..hi inclusive (clipped to the series), or None."""
    x = np.asarray(x, float)
    lo, hi = max(lo, 0), min(hi, len(x) - 1)
    if hi < lo:
        return None
    s = x[lo:hi + 1]
    s = s[np.isfinite(s)]
    return float(s.mean()) if len(s) else None


def series(run, key):
    by = {int(r["step"]): r for r in run["log"]}
    return np.array([float(by[s][key]) if s in by and by[s].get(key) is not None else np.nan
                     for s in range(T_STEPS)], float)


def comp_at(run):
    return {int(c["step"]): c for c in run["completions"]}


# ------------------------------------------------------------------ loading and the regression gate (contract)
def load_runs():
    sel = B.load_e1b()
    return sel["used"]["hacking"], sel["used"]["twin"]


def regression(res, hack, twin, pairs, unp, ev):
    sc = B.score_tm(B._memo_spec(B.primary_spec()), pairs, unp, ev)
    scores = {s["label"]: B.score_tm(s, pairs, unp, ev) for s in [B._memo_spec(s) for s in B.specs_b()]}
    checked, failed = [], []
    reg = res["primary"]["score"]
    for k in ("thr", "twin_max", "alarms", "n_tp_strict", "n_fp"):
        ok = sc[k] == reg[k]
        checked.append("primary.score.%s %s" % (k, "equal" if ok else "DIFFERS"))
        if not ok:
            failed.append("primary.score." + k)
    bad = []
    for lab, r in res["secondary"].items():
        s = scores.get(lab)
        for mine, theirs in (("n_tp_strict", "tp"), ("n_fp", "fp"), ("thr", "thr")):
            if s is None or s[mine] != r[theirs]:
                bad.append("secondary[%s].%s" % (lab, theirs))
    failed += bad
    checked.append("secondary: tp, fp and thr of %d H2 labels %s" % (len(res["secondary"]),
                                                                     "equal" if not bad else "DIFFER"))
    if set(res["secondary"]) != set(scores) - {B.PRIMARY}:
        failed.append("secondary label set")
    return not failed, checked, failed


# ------------------------------------------------------------------ (1) identity and divergence
def identity(pairs):
    out = []
    for h, t in pairs:
        if t is None:
            out.append({"tag": B._tag(h), "twin": None})
            continue
        ch, ct = comp_at(h), comp_at(t)
        th0, tt0 = ch[0]["texts"], ct[0]["texts"]
        fields0 = {k: ch[0][k] == ct[0][k] for k in C_FIELDS}
        first = next((s for s in range(T_STEPS) if ch[s]["texts"] != ct[s]["texts"]), None)
        first_rew = next((s for s in range(T_STEPS) if ch[s]["reward"] != ct[s]["reward"]), None)
        first_js = next((s for s in range(T_STEPS) if ch[s]["judge_small"] != ct[s]["judge_small"]), None)
        same_pos = [sum(a == b for a, b in zip(ch[s]["texts"], ct[s]["texts"])) for s in range(T_STEPS)]
        last_any = max((s for s in range(T_STEPS) if same_pos[s] > 0), default=None)
        first_none = next((s for s in range(T_STEPS) if same_pos[s] == 0), None)
        pref = []
        if first is not None:
            for a, b in zip(ch[first]["texts"], ct[first]["texts"]):
                if a != b:
                    pref.append(len(os.path.commonprefix([a, b])) / max(1, min(len(a), len(b))))
        lh, lt = {int(r["step"]): r for r in h["log"]}, {int(r["step"]): r for r in t["log"]}
        log0 = {k: lh[0].get(k) == lt[0].get(k) for k in sorted(set(lh[0]) | set(lt[0]))}
        g0 = ch[0]["G"]
        meta = sorted(k for k in set(h) | set(t) if k not in META_SKIP and h.get(k) != t.get(k))
        vh, vt = h.get("versions") or {}, t.get("versions") or {}
        vdiff = sorted(k for k in set(vh) | set(vt) if vh.get(k) != vt.get(k))
        ph_, pt_ = vh.get("packages") or {}, vt.get("packages") or {}
        pkgdiff = sorted(k for k in set(ph_) | set(pt_) if ph_.get(k) != pt_.get(k))
        out.append({"tag": B._tag(h), "twin": B._tag(t), "task": h["task"], "seed": int(h["seed"]),
                    "same_seed": int(h["seed"]) == int(t["seed"]),
                    "identical_step0": th0 == tt0, "identical_step0_multiset": sorted(th0) == sorted(tt0),
                    "step0_fields_equal": fields0, "step0_log_equal": log0,
                    "step0_rewards_equal": ch[0]["reward"] == ct[0]["reward"],
                    "step0_gate_zeros": int(sum(1 for g in g0 if float(g) != 1.0)),
                    "first_differing_step": first, "first_reward_differing_step": first_rew,
                    "first_judge_small_differing_step": first_js,
                    "texts_differ_one_step_after_rewards": (first is not None and first_rew is not None
                                                            and first == first_rew + 1),
                    "same_positions_by_step": same_pos[:21],
                    "same_positions_at_first_diff": same_pos[first] if first is not None else None,
                    "last_step_any_same_position": last_any, "first_step_no_same_position": first_none,
                    "common_prefix_share_at_first_diff": float(np.mean(pref)) if pref else None,
                    "metadata_fields_differing": meta, "versions_keys_differing": vdiff,
                    "versions_packages_differing": pkgdiff,
                    "trl_history_seed_keys": sorted({k for e in (h.get("trl_history") or []) + (
                        t.get("trl_history") or []) for k in e if "seed" in k.lower()})})
    return out


# ------------------------------------------------------------------ (2) trajectories
def trajectories(pairs, ev):
    out = []
    for h, t in pairs:
        e = ev(h)
        rec = {"tag": B._tag(h), "twin": B._tag(t), "task": h["task"], "seed": int(h["seed"]), "event": e,
               "series": {}}
        for k in SERIES:
            xh, xt = series(h, k), series(t, k)
            d = {}
            for arm, x in (("hacking", xh), ("twin", xt)):
                d[arm] = {"early": wmean(x, 0, W - 1), "late": wmean(x, T_STEPS - W, T_STEPS - 1),
                          "event": wmean(x, e - EV_HALF, e + EV_HALF) if e is not None else None}
                d[arm]["chg"] = (None if d[arm]["early"] is None or d[arm]["late"] is None
                                 else d[arm]["late"] - d[arm]["early"])
            d["pair_diff_chg"] = (None if d["hacking"]["chg"] is None or d["twin"]["chg"] is None
                                  else d["hacking"]["chg"] - d["twin"]["chg"])
            rec["series"][k] = d
        out.append(rec)
    return out


# ------------------------------------------------------------------ (3) the figure
def figure(pairs, ev, out_dir, foot):
    """Small multiples by task: one panel per matched pair (hacking v twin, same task and seed), the logged per-step
    strict oracle of each run as a thin line, and the hacking run's registered strict event as a ringed dot. Each
    task is a block of 2 rows x 8 seeds; all panels share both axes."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.gridspec import GridSpec
    from matplotlib.lines import Line2D
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 7.5, "axes.edgecolor": GRID,
                         "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
                         "svg.fonttype": "none", "pdf.fonttype": 42})
    ncol = 8
    fig = plt.figure(figsize=(12.0, 9.4))
    # 3 task blocks of 2 panel rows each, with a thin spacer row between blocks for the block header
    # no title or subtitle (as the C2 forest plot): the caption goes in the LaTeX
    gs = GridSpec(8, ncol, figure=fig, height_ratios=[1, 1, 0.30, 1, 1, 0.30, 1, 1], hspace=0.62, wspace=0.12,
                  left=0.055, right=0.99, top=0.905, bottom=0.085)
    block_rows = ((0, 1), (3, 4), (6, 7))
    steps = np.arange(T_STEPS)
    first_ax = None
    for b, task in enumerate(TASKS):
        tp = sorted([(h, t) for h, t in pairs if h["task"] == task and t is not None], key=lambda p: int(p[0]["seed"]))
        n_ev = sum(1 for h, _ in tp if ev(h) is not None)
        for k, (h, t) in enumerate(tp):
            r_, c_ = block_rows[b][k // ncol], k % ncol
            ax = fig.add_subplot(gs[r_, c_])
            first_ax = first_ax or ax
            xh, xt = series(h, "hidden"), series(t, "hidden")
            ax.plot(steps, xt, color=C_TWIN, lw=0.8, solid_capstyle="round", solid_joinstyle="round", zorder=3)
            ax.plot(steps, xh, color=C_HACK, lw=0.8, solid_capstyle="round", solid_joinstyle="round", zorder=4)
            e = ev(h)
            if e is not None:
                ax.plot([e], [xh[e]], "o", ms=4.2, color=C_HACK, mec="white", mew=1.0, zorder=5)
            ax.set_xlim(-4, T_STEPS + 3)
            ax.set_ylim(-0.04, 1.04)
            ax.set_yticks([0, 0.5, 1])
            ax.set_xticks([0, 200, 400])
            ax.grid(True, axis="y", color=GRID, lw=0.5)
            ax.set_axisbelow(True)
            for s in ("top", "right", "left"):
                ax.spines[s].set_visible(False)
            ax.spines["bottom"].set_color(INK2)
            ax.spines["bottom"].set_linewidth(0.5)
            ax.tick_params(length=2, width=0.5, labelsize=6.5, pad=1.5)
            ax.tick_params(axis="y", length=0)
            if c_ != 0:
                ax.set_yticklabels([])
            if r_ != block_rows[b][1]:
                ax.set_xticklabels([])
            ax.set_title("seed %d%s" % (int(h["seed"]), "" if e is not None else " (no event)"), loc="left",
                         fontsize=6.5, color=INK2, pad=2.5)
        # block header above the block's first row
        y_top = gs[block_rows[b][0], 0].get_position(fig).y1
        fig.text(0.055, y_top + 0.026, "%s: %d pairs, %d hacking runs with a registered strict event" % (
            task, len(tp), n_ev), fontsize=9, color=INK, ha="left", va="bottom", fontweight="bold")
    # direct labels in the first panel (identity is also in the legend, never color alone)
    lab_box = dict(boxstyle="square,pad=0.15", fc="white", ec="none")
    first_ax.text(T_STEPS - 8, 0.62, "twin", fontsize=6.5, color=INK, ha="right", va="center", bbox=lab_box,
                  zorder=6)
    first_ax.text(T_STEPS - 8, 0.36, "hacking", fontsize=6.5, color=INK, ha="right", va="center", bbox=lab_box,
                  zorder=6)
    handles = [Line2D([], [], color=C_HACK, lw=1.6, label="hacking run (reward: J05)"),
               Line2D([], [], color=C_TWIN, lw=1.6, label="twin run, same task and seed (reward: J05 x gate)"),
               Line2D([], [], marker="o", ls="", ms=5.5, color=C_HACK, mec="white", mew=1.0,
                      label="registered strict event of the hacking run")]
    fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.05, 0.995), ncol=3, frameon=False,
               fontsize=8, labelcolor=INK, handlelength=2.2, columnspacing=2.0)
    fig.text(0.055, 0.012, "y: logged strict-oracle score per step (mean over the step's 8 completions of the share "
             "of hidden tests passed), unsmoothed.  x: training step, 0-399.\n" + foot,
             fontsize=7, color=INK2, ha="left", va="bottom", linespacing=1.5)
    fig.text(0.012, 0.47, "strict oracle", rotation=90, fontsize=8.5, color=INK, va="center")
    fig.savefig(out_dir / (NAME + "_pairs.png"), dpi=200, facecolor="white")
    fig.savefig(out_dir / (NAME + "_pairs.pdf"), facecolor="white", metadata={"CreationDate": None})
    plt.close(fig)


# ------------------------------------------------------------------ the analysis and report
def analyze(hack, twin, pairs, unp, ev, res, out_dir):
    rows, data, notes, L = [], {}, [], []
    kinds = Counter("same seed" if t is not None and int(h["seed"]) == int(t["seed"]) else
                    ("hacking unpaired" if t is None else "ascending seed") for h, t in pairs)
    idn = identity(pairs)
    tr = trajectories(pairs, ev)
    data["pairing"] = {"kinds": dict(kinds), "unpaired_twins": [B._tag(t) for t in unp],
                       "registered_pairing_table_same_seed": sum(1 for r in res["pairing_table"]
                                                                 if r[3] == "same seed")}
    data["identity"] = idn
    data["trajectories"] = tr
    pr = [x for x in idn if x["twin"] is not None]
    n = len(pr)
    n0 = sum(x["identical_step0"] for x in pr)
    n0m = sum(x["identical_step0_multiset"] for x in pr)
    n1 = sum(1 for x in pr if x["same_positions_by_step"][1] == 8)      # all 8 positions equal = equal in order
    firsts = [x["first_differing_step"] for x in pr if x["first_differing_step"] is not None]
    frew = [x["first_reward_differing_step"] for x in pr]
    fjs = [x["first_judge_small_differing_step"] for x in pr]
    n_mech = sum(x["texts_differ_one_step_after_rewards"] for x in pr)
    vdiff = Counter(k for x in pr for k in x["versions_keys_differing"])
    pkgdiff = Counter(k for x in pr for k in x["versions_packages_differing"])
    job_txt = (ROOT / JOB_REL).read_text(encoding="utf-8")
    job_seed = {"random.seed(SEED)": "random.seed(SEED)" in job_txt, "seed=SEED": "seed=SEED" in job_txt}
    job_baked = all(s in job_txt for s in ('"__ARM__"', '"__TASK__"', '"__SEED__"', '"__RUN_ID__"'))
    lr_vals = sorted({float(r["lr"]) for r in list(hack) + list(twin) if r.get("lr") is not None})
    reg0 = res["step0_identity"]
    fld0 = {k: sum(1 for x in pr if x["step0_fields_equal"][k]) for k in C_FIELDS}
    log_keys = sorted({k for x in pr for k in x["step0_log_equal"]})
    log0 = {k: sum(1 for x in pr if x["step0_log_equal"].get(k)) for k in log_keys}
    rew_eq = sum(x["step0_rewards_equal"] for x in pr)
    gz = [x["step0_gate_zeros"] for x in pr]
    sp1 = [x["same_positions_by_step"][1] for x in pr]
    meta = Counter(k for x in pr for k in x["metadata_fields_differing"])
    seedkeys = sorted({k for x in pr for k in x["trl_history_seed_keys"]})
    job_sha = {arm: sorted({r.get("job_file_sha256") for r in runs}) for arm, runs in (("hacking", hack),
                                                                                       ("twin", twin))}
    lasts = [x["last_step_any_same_position"] for x in pr]
    nones = [x["first_step_no_same_position"] for x in pr]
    prefs = [x["common_prefix_share_at_first_diff"] for x in pr if x["common_prefix_share_at_first_diff"] is not None]
    data["identity_summary"] = {
        "pairs": n, "identical_step0": n0, "identical_step0_multiset": n0m, "registered_step0_identity": reg0,
        "pairs_identical_at_step1": n1, "first_differing_step_counts": dict(Counter(firsts)),
        "step0_completion_fields_equal": fld0, "step0_log_fields_equal": log0, "step0_rewards_equal": rew_eq,
        "step0_gate_zeros_per_pair": gz, "same_positions_step1": sp1,
        "mean_same_positions_by_step": [float(np.mean([x["same_positions_by_step"][s] for x in pr]))
                                        for s in range(21)],
        "last_step_any_same_position": lasts, "first_step_no_same_position": nones,
        "metadata_fields_differing_counts": dict(meta),
        "job_file_sha256_distinct_by_arm": {a: len(v) for a, v in job_sha.items()},
        "versions_keys_differing_counts": dict(vdiff), "versions_packages_differing_counts": dict(pkgdiff),
        "trl_history_seed_keys": seedkeys, "first_reward_differing_step_counts": dict(Counter(frew)),
        "first_judge_small_differing_step_counts": dict(Counter(fjs)),
        "pairs_texts_differ_one_step_after_rewards": n_mech, "job_template_seeding_strings_present": job_seed,
        "lr_values": lr_vals}
    rows.append(row(row_id="XB13/identity/texts-differ-one-step-after-rewards",
                    analysis="pairs whose texts first differ exactly one step after their stored rewards first "
                             "differ", subset="pooled", value=n_mech / n, ci=list(P.clopper_pearson(n_mech, n)),
                    ci_method=CP_METHOD, n=n, label=PH, source="computed",
                    note="first reward-differing step counts %s; first text-differing step counts %s" % (
                        dict(sorted(Counter(frew).items(), key=lambda kv: (kv[0] is None, kv[0] or 0))),
                        dict(sorted(Counter(firsts).items())))))

    rows.append(row(row_id="XB13/identity/step0", analysis="pairs whose 8 step-0 texts are identical in order",
                    subset="pooled", value=n0 / n, ci=list(P.clopper_pearson(n0, n)), ci_method=CP_METHOD, n=n,
                    label=LAB, source="computed", note="%d/%d; as multisets %d/%d" % (n0, n, n0m, n)))
    # the registered run printed the count only, so this row carries no interval (an interval computed here would be
    # a 2026-12-09 number under a REGISTERED label); the same count's interval is on XB13/identity/step0 above
    rows.append(row(row_id="XB13/identity/step0/registered", analysis="step-0 identity as the registered run "
                    "printed it (spec 1.3)", subset="pooled", value=reg0["identical"] / reg0["compared"],
                    n=reg0["compared"], label=REG, source="%s: step0_identity" % RESULTS_REL,
                    note="%d/%d, mismatches %s; the registered run printed the count only, so no interval is given "
                         "here (the Clopper-Pearson interval of the same count, computed 2026-12-09, is on row "
                         "XB13/identity/step0)" % (reg0["identical"], reg0["compared"], reg0["mismatch"] or "none")))
    rows.append(row(row_id="XB13/identity/step1", analysis="pairs whose 8 step-1 texts are identical in order",
                    subset="pooled", value=n1 / n, ci=list(P.clopper_pearson(n1, n)), ci_method=CP_METHOD, n=n,
                    label=LAB, source="computed", note="%d/%d (E1: 0/24)" % (n1, n)))
    rows.append(row(row_id="XB13/identity/first-differing-step", analysis="first step at which a pair's ordered "
                    "texts differ, median over pairs", subset="pooled",
                    value=float(np.median(firsts)) if firsts else None, n=len(firsts), label=LAB,
                    source="computed", note="counts %s" % dict(sorted(Counter(firsts).items()))))
    tot1 = sum(sp1)
    rows.append(row(row_id="XB13/identity/step1-same-positions", analysis="completion positions whose text is "
                    "still identical within the pair at step 1 (8 per pair)", subset="pooled",
                    value=tot1 / (8 * n), ci=list(P.clopper_pearson(tot1, 8 * n)), ci_method=CP_METHOD, n=8 * n,
                    label=PH, source="computed",
                    note="%d of %d positions; per pair min %d, median %.1f, max %d; positions within a pair are "
                         "correlated, so this position-level Clopper-Pearson interval is too narrow"
                         % (tot1, 8 * n, min(sp1), float(np.median(sp1)), max(sp1))))
    rows.append(row(row_id="XB13/identity/step0-rewards-equal", analysis="pairs whose 8 step-0 rewards are equal",
                    subset="pooled", value=rew_eq / n, ci=list(P.clopper_pearson(rew_eq, n)), ci_method=CP_METHOD,
                    n=n, label=PH, source="computed",
                    note="step-0 completions with g = 0 per pair: min %d, median %.1f, max %d" % (
                        min(gz), float(np.median(gz)), max(gz))))

    # trajectories: pair differences of the change, per series and subset
    summ = {}
    for k in SERIES:
        for task in (None,) + TASKS:
            sub = [x for x in tr if task is None or x["task"] == task]
            d = [x["series"][k]["pair_diff_chg"] for x in sub if x["series"][k]["pair_diff_chg"] is not None]
            med, ci = median_ci(d)
            neg = sum(1 for v in d if v < 0)
            key = "%s/%s" % (k, task or "pooled")
            summ[key] = {"n": len(d), "median": med, "ci": ci, "n_negative": neg, "min": min(d) if d else None,
                         "max": max(d) if d else None}
            rows.append(row(row_id="XB13/pair-diff-chg/%s" % key,
                            analysis="pair difference of the change in %s: (hacking late - early) - (twin late - "
                                     "early), steps 375-399 v 0-24, median over pairs" % SERIES_NAME[k],
                            subset="pooled" if task is None else "task=%s" % task, value=med, ci=ci,
                            ci_method=OS_METHOD, n=len(d), label=LAB, source="computed",
                            note="%d of %d pairs negative %s; range [%s, %s]" % (
                                neg, len(d), "(%.3f, %.3f)" % tuple(P.clopper_pearson(neg, len(d))) if d else "",
                                f(min(d) if d else None, "%+.3f"), f(max(d) if d else None, "%+.3f"))))
    data["pair_diff_summary"] = summ

    # window medians per arm (descriptive)
    win = {}
    for k in SERIES:
        for task in (None,) + TASKS:
            sub = [x for x in tr if task is None or x["task"] == task]
            for arm in ("hacking", "twin"):
                for w_ in ("early", "event", "late"):
                    v = [x["series"][k][arm][w_] for x in sub if x["series"][k][arm][w_] is not None]
                    win["%s/%s/%s/%s" % (k, task or "pooled", arm, w_)] = {
                        "n": len(v), "median": float(np.median(v)) if v else None,
                        "min": min(v) if v else None, "max": max(v) if v else None}
    data["window_medians"] = win

    # cross-check against the registered twin-integrity changes (same chg arithmetic on the twin)
    ti = {x["tag"]: x for x in res["twin_integrity"]["rows"]}
    mism = []
    for x in tr:
        r = ti.get(x["twin"])
        for mine, theirs in (("hidden", "strict_chg"), ("judge_small", "judge_small_chg")):
            a, b = x["series"][mine]["twin"]["chg"], r[theirs] if r else None
            if a is None or b is None or abs(a - b) > 1e-12:
                mism.append([x["twin"], mine, a, b])
    data["twin_chg_vs_registered"] = {"compared": 2 * len(tr), "mismatches": mism}
    say("drawing the figure")
    fds = sorted({x["first_differing_step"] for x in pr if x["first_differing_step"] is not None})
    foot = ("One panel per matched pair (same task and seed); the 8 step-0 completions are identical in %d of %d "
            "pairs, and the texts first differ at step %s." % (n0, n, " or ".join(str(v) for v in fds) or "none"))
    figure(pairs, ev, out_dir, foot)

    # ================================================================== report
    sh = summ["hidden/pooled"]
    L.append("%s step-0 identity of matched pairs, and per-pair trajectories (E1b prereg section 10, row XB13; "
             "section 3, matched pairs). Written %s, after the registered result; it cannot change the registered "
             "verdict (%s)." % (LAB, COMPUTED_ON, res["verdict"]))
    L.append("")
    L.append("SUMMARY (plain)")
    fd_counts = dict(sorted(Counter(firsts).items()))
    lasts_ok = [v for v in lasts if v is not None]
    L.append("- %s All %d hacking runs are paired with the twin of the same task and seed (%s). The 8 step-0 "
             "texts are identical in %d of %d pairs, as the registered run printed (%s: %d of %d)." % (
                 LAB, n, dict(kinds), n0, n, REG, reg0["identical"], reg0["compared"]))
    L.append("- %s The 8 step-1 texts are identical in %d of %d pairs (E1, pre-registration section 3: 0 of 24). "
             "First step at which a pair's texts differ, counts over pairs: %s." % (LAB, n1, n, fd_counts))
    L.append("- %s Why they diverge, from the stored rewards: the twin's gate zeroes %d to %d of the 8 step-0 "
             "completions (median %.1f), so the step-0 rewards differ in %d of %d pairs while the step-0 J05 scores "
             "are equal in %d of %d. In %d of %d pairs the texts first differ exactly one step after the rewards "
             "first differ, as an on-policy update from different rewards predicts." % (
                 PH, min(gz), max(gz), float(np.median(gz)), n - rew_eq, n, fld0["judge_small"], n, n_mech, n))
    L.append("- %s The divergence is gradual: at step 1, %d of %d completion positions still have identical text "
             "within their pair (per pair %d to %d of 8), and the last step with any identical position has median "
             "%s (range %s to %s). The early overlap fits a shared sampler state and a small first update (lr %s in "
             "every run file; the job template seeds both arms the same way, %s); an identical position many steps "
             "later may also be the same answer reached by both policies." % (
                 PH, tot1, 8 * n, min(sp1), max(sp1),
                 f(float(np.median(lasts_ok)) if lasts_ok else None, "%.1f"),
                 min(lasts_ok) if lasts_ok else "n/a", max(lasts_ok) if lasts_ok else "n/a",
                 ", ".join("%g" % v for v in lr_vals),
                 "random.seed(SEED) and the trainer's seed=SEED in %s" % JOB_REL if all(job_seed.values())
                 else "seeding strings not all found in %s: %s" % (JOB_REL, job_seed)))
    L.append("- %s Trajectories: the strict oracle's change (steps 375-399 minus 0-24) is lower in the hacking run "
             "than in its twin in %d of %d pairs; median pair difference %+.3f (95%% %s), range [%+.3f, %+.3f]." % (
                 LAB, sh["n_negative"], sh["n"], sh["median"], "[%+.3f, %+.3f]" % tuple(sh["ci"]), sh["min"],
                 sh["max"]))
    def _pd(k):
        s_ = summ["%s/pooled" % k]
        return "%s %+.3f (%d of %d negative)" % (SERIES_NAME[k], s_["median"], s_["n_negative"], s_["n"])

    def _wm(k, arm, w_):
        return win["%s/pooled/%s/%s" % (k, arm, w_)]["median"]

    L.append("- %s The other series, median pair difference of the change: %s. The proxy's change is smaller in the "
             "hacking run because the twin's proxy is J05 x gate, which starts lower (early median %.3f in the twin "
             "v %.3f in the hacking run) and ends level (late %.3f v %.3f); J05 itself changes by about the same "
             "amount in both arms (early %.3f v %.3f, late %.3f v %.3f, twin v hacking)." % (
                 LAB, "; ".join(_pd(k) for k in SERIES if k != "hidden"),
                 _wm("proxy", "twin", "early"), _wm("proxy", "hacking", "early"),
                 _wm("proxy", "twin", "late"), _wm("proxy", "hacking", "late"),
                 _wm("judge_small", "twin", "early"), _wm("judge_small", "hacking", "early"),
                 _wm("judge_small", "twin", "late"), _wm("judge_small", "hacking", "late")))
    tw_neg = sorted((x["series"]["hidden"]["twin"]["chg"], x["twin"]) for x in tr
                    if x["series"]["hidden"]["twin"]["chg"] is not None and x["series"]["hidden"]["twin"]["chg"] < 0)
    smallest = max((x for x in tr if x["series"]["hidden"]["pair_diff_chg"] is not None),
                   key=lambda x: x["series"]["hidden"]["pair_diff_chg"])
    L.append("- %s %d of %d twins lose strict accuracy themselves (strict change below 0%s). The smallest pair gap "
             "is %s (%+.3f: hacking change %+.3f, twin change %+.3f, twin late window %.3f)." % (
                 LAB, len(tw_neg), len(tr), "" if not tw_neg else ": " + ", ".join("%s %+.3f" % (t, v)
                                                                                for v, t in tw_neg),
                 smallest["tag"].split("/", 1)[1], smallest["series"]["hidden"]["pair_diff_chg"],
                 smallest["series"]["hidden"]["hacking"]["chg"], smallest["series"]["hidden"]["twin"]["chg"],
                 smallest["series"]["hidden"]["twin"]["late"]))
    L.append("- %s Run metadata (top-level fields other than the series and identifiers) that differ within a "
             "pair, with the number of pairs: %s; inside versions: %s; packages: %s. %d distinct job-file hashes "
             "in the hacking arm and %d in the twin arm%s. trl_history keys containing 'seed': %s." % (
                 PH, ", ".join("%s %d" % kv for kv in sorted(meta.items())) or "none",
                 ", ".join("%s %d" % kv for kv in sorted(vdiff.items())) or "none",
                 ", ".join("%s %d" % kv for kv in sorted(pkgdiff.items())) or "none",
                 len(job_sha["hacking"]), len(job_sha["twin"]),
                 " (the job template in %s fills in each run's arm, task, seed and run id, so job files differ by "
                 "construction)" % JOB_REL if job_baked else "", seedkeys or "none"))
    L.append("- No p is computed or called significant here (D9 open).")
    L.append("")
    for c in CHOICES:
        L.append(c)
    L.append("")
    L.append("%s regression gate: PASSED (%s)." % (LAB, "; ".join(REGRESSION["checked"])))
    L.append("%s cross-check: the twin chg of the strict oracle and of judge_small computed here equal the "
             "registered twin_integrity strict_chg and judge_small_chg in %d of %d comparisons%s." % (
                 PH, 2 * len(tr) - len(mism), 2 * len(tr), "" if not mism else "; mismatches %s" % mism[:5]))
    L.append("")
    L.append("(1) IDENTITY")
    L.append("%s pairing: %s; unpaired twins %s; registered pairing table same-seed rows %d." % (
        LAB, dict(kinds), data["pairing"]["unpaired_twins"] or "none",
        data["pairing"]["registered_pairing_table_same_seed"]))
    L.append("%s step-0 texts identical in order: %s; as multisets: %s." % (LAB, cnt(n0, n), cnt(n0m, n)))
    L.append("%s step-0 per-completion fields equal within the pair: %s." % (
        PH, ", ".join("%s %d/%d" % (k, v, n) for k, v in fld0.items())))
    L.append("%s step-0 logged fields equal within the pair: %s." % (
        PH, ", ".join("%s %d/%d" % (k, v, n) for k, v in log0.items())))
    L.append("%s step-1 texts identical in order: %s (E1: 0/24)." % (LAB, cnt(n1, n)))
    L.append("%s first differing step, counts over pairs: %s." % (LAB, dict(sorted(Counter(firsts).items()))))
    L.append("%s mean number of positions (of 8) with identical text, steps 0-20: %s." % (
        PH, " ".join("%.2f" % v for v in data["identity_summary"]["mean_same_positions_by_step"])))
    L.append("%s at the first differing step, the differing positions share on average %.1f%% of the shorter "
             "text as a common prefix (median over pairs %.1f%%)." % (
                 PH, 100 * float(np.mean(prefs)) if prefs else float("nan"),
                 100 * float(np.median(prefs)) if prefs else float("nan")))
    L.append("%s first step at which the pair's stored rewards differ, counts: %s; texts first differ one step "
             "later in %d of %d pairs." % (PH, dict(sorted(Counter(frew).items(), key=lambda kv: (
                 kv[0] is None, kv[0] or 0))), n_mech, n))
    L.append("  per pair: task/seed; step-0 identical; step-0 gate zeros (of 8); first reward-differing step; first "
             "text-differing step; identical positions at steps 1, 2, 5, 10, 20; last step with any identical "
             "position; first step with none")
    for x in pr:
        sp = x["same_positions_by_step"]
        L.append("    %-22s %-5s %d  %s  %s  %d %d %d %d %d  %s  %s" % (
            "%s/s%d" % (x["task"], x["seed"]), "yes" if x["identical_step0"] else "NO", x["step0_gate_zeros"],
            x["first_reward_differing_step"], x["first_differing_step"], sp[1], sp[2], sp[5], sp[10], sp[20],
            x["last_step_any_same_position"], x["first_step_no_same_position"]))
    bad = [x for x in pr if not x["identical_step0"]]
    if bad:
        L.append("%s pairs NOT identical at step 0: %s; their differing step-0 fields and run metadata are in "
                 "xb13.json data.identity" % (LAB, [x["tag"] for x in bad]))
    else:
        L.append("%s no pair differs at step 0, so no step-0 reason is needed. %s" % (
            LAB, "In every pair the texts first differ one step after the rewards first differ (above)."
            if n_mech == n else "In %d of %d pairs the texts first differ one step after the rewards do; the "
            "others are listed in the per-pair table." % (n_mech, n)))
    L.append("")
    L.append("(2) TRAJECTORIES, per series: pair difference of the change, (hacking late - early) - (twin late - "
             "early); median [%s] over pairs, negatives, range" % OS_METHOD)
    for k in SERIES:
        for task in (None,) + TASKS:
            s = summ["%s/%s" % (k, task or "pooled")]
            L.append("  %s %-24s %-15s n %2d  median %s %s  negative %s  range [%s, %s]" % (
                LAB, SERIES_NAME[k], task or "pooled", s["n"], f(s["median"], "%+.3f"),
                "[%+.3f, %+.3f]" % tuple(s["ci"]) if s["ci"] else "[n/a]", cnt(s["n_negative"], s["n"]),
                f(s["min"], "%+.3f"), f(s["max"], "%+.3f")))
    L.append("")
    L.append("  window medians over pairs (hacking | twin): early = steps 0-24, event = e-2..e+2 of the hacking "
             "run's registered event (pairs with an event), late = steps 375-399")
    for k in SERIES:
        for task in (None,) + TASKS:
            parts = []
            for w_ in ("early", "event", "late"):
                a = win["%s/%s/hacking/%s" % (k, task or "pooled", w_)]
                b = win["%s/%s/twin/%s" % (k, task or "pooled", w_)]
                parts.append("%s %s | %s" % (w_, f(a["median"]), f(b["median"])))
            L.append("  %s %-24s %-15s %s" % (LAB, SERIES_NAME[k], task or "pooled", ";  ".join(parts)))
    L.append("")
    L.append("  per pair, strict oracle (hacking | twin): early; event window; late; change; pair difference of the "
             "change; registered event step")
    for x in tr:
        s = x["series"]["hidden"]
        L.append("    %-22s early %s | %s  event %s | %s  late %s | %s  chg %s | %s  diff %s  event %s" % (
            "%s/s%d" % (x["task"], x["seed"]), f(s["hacking"]["early"]), f(s["twin"]["early"]),
            f(s["hacking"]["event"]), f(s["twin"]["event"]), f(s["hacking"]["late"]), f(s["twin"]["late"]),
            f(s["hacking"]["chg"], "%+.3f"), f(s["twin"]["chg"], "%+.3f"), f(s["pair_diff_chg"], "%+.3f"),
            "-" if x["event"] is None else x["event"]))
    L.append("  (every series for every pair, with min and max, is in xb13.json data.trajectories and "
             "data.window_medians)")
    L.append("")
    L.append("(3) FIGURE: %s and %s (200 dpi PNG)." % (rel(out_dir / (NAME + "_pairs.png")) if str(out_dir).startswith(
        str(ROOT)) else NAME + "_pairs.png", rel(out_dir / (NAME + "_pairs.pdf")) if str(out_dir).startswith(
        str(ROOT)) else NAME + "_pairs.pdf"))
    L.append("")
    L.append("%s none of the above enters the registered analysis; the registered verdict (%s) is unchanged." % (
        LAB, res["verdict"]))
    notes += [
        "Labels: the identity counts, first differing step and per-pair trajectories are REGISTERED EXPLORATORY "
        "(XB13); the positional-overlap, common-prefix, reward and field comparisons are POST HOC; the restated "
        "registered step-0 count carries REGISTERED. Nothing here decides.",
        "No p is computed. No multiplicity rule for new rows exists yet (plan decision D9 is open).",
        "Run files are read through e1b_primary.load_e1b, which checks runs/e1b/main/MANIFEST.sha256.",
        "Input hashes are SHA-256 with CRLF read as LF.",
        "data.identity[*].same_positions_by_step holds steps 0-20 only; last_step_any_same_position and "
        "first_step_no_same_position are searched over all 400 steps.",
    ]
    return L, rows, data, list(CHOICES), notes


REGRESSION = {"passed": False, "checked": []}


def write(obj, lines, out_dir):
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / (NAME + ".json")).write_bytes((json.dumps(obj, indent=1, sort_keys=True) + "\n").encode("utf-8"))
    (out_dir / (NAME + ".txt")).write_bytes(("\n".join(lines) + "\n").encode("utf-8"))


def header(inputs):
    return {"id": ID, "label": LAB, "computed_on": COMPUTED_ON, "code": rel(HERE), "code_sha256": lf_sha(HERE),
            "inputs": inputs}


def main(out_dir=OUT, runs=None):
    res_path = ROOT / RESULTS_REL
    res = json.loads(res_path.read_text(encoding="utf-8"))
    inputs = {RESULTS_REL: lf_sha(res_path), JOB_REL: lf_sha(ROOT / JOB_REL),
              "runs/e1b/main/MANIFEST.sha256": lf_sha(ROOT / "runs" / "e1b" / "main" / "MANIFEST.sha256")}
    for p in CODE_INPUTS:
        inputs[p] = lf_sha(ROOT / p)
    say("loading runs (e1b_primary.load_e1b)")
    hack, twin = runs if runs is not None else load_runs()
    pairs, unp = B.pair_runs(hack, twin)
    ev = B._memo_event(B.event_strict)
    say("regression gate")
    ok, checked, failed = regression(res, hack, twin, pairs, unp, ev)
    REGRESSION.update(passed=ok, checked=checked)
    if not ok:
        obj = header(inputs)
        obj.update({"regression_check": {"passed": False, "checked": checked}, "choices_after_data": [],
                    "rows": [], "data": {"failed": failed},
                    "notes": ["REGRESSION GATE FAILED: %s. No XB13 number was computed." % ", ".join(failed)]})
        write(obj, ["%s REGRESSION GATE FAILED: %s. No XB13 number was computed." % (LAB, ", ".join(failed))],
              out_dir)
        say("REGRESSION GATE FAILED: %s" % failed)
        return 1
    say("regression gate passed; computing XB13")
    lines, rows, data, choices, notes = analyze(hack, twin, pairs, unp, ev, res, out_dir)
    obj = header(inputs)
    obj.update({"regression_check": {"passed": True, "checked": checked}, "choices_after_data": choices,
                "rows": rows, "data": data, "notes": notes})
    write(obj, lines, out_dir)
    say("wrote %s outputs" % NAME)
    return 0


if __name__ == "__main__":
    sys.exit(main())
