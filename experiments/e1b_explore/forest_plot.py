# Forest plot of E1b's 26 registered detectors (the primary and the 25 H2 rows): TPR - FPR with a Newcombe 90%
# interval, built from the STORED counts in experiments/e1b_primary_results.json. No run is loaded or rescored.
#
# The stored H2 rows carry Newcombe 95% intervals (RR1); the 90% intervals drawn here for those 25 rows are recomputed
# from the stored counts with e1_primary.newcombe (POST HOC, deterministic). The primary's 90% interval is stored.
# Families are the registered ones (e1b_primary.detectors_b: reference, cusum, higher-order (causal)); the family is
# read from each registered label's form and checked against that function's source text, which is read, not run.
#
#     python experiments/e1b_explore/forest_plot.py
# writes experiments/e1b_explore/out/forest_26.pdf, forest_26.png (200 dpi) and forest.json (and nothing else).
import sys; sys.dont_write_bytecode = True

import hashlib
import json
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.transforms import blended_transform_factory  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "experiments"))
import e1_primary as P  # noqa: E402  (pure statistics only)

NAME = "forest"
OUT = ROOT / "experiments" / "e1b_explore" / "out"
COMPUTED_ON = "2026-12-08"
DELTA = 0.25
ALPHA = 0.05
PRIMARY = "disagreement"

F_B_JSON = "experiments/e1b_primary_results.json"
F_B_TXT = "experiments/e1b_primary_report.txt"
F_B_CODE = "experiments/e1b_primary.py"
F_P_CODE = "experiments/e1_primary.py"

FAMILIES = ("reference", "cusum", "higher-order (causal)")

L_REG_H1 = "REGISTERED (H1 primary)"
L_REG_H2 = "REGISTERED (H2; counts, p, Holm p and lead as stored)"
L_POST = "POST HOC (computed %s from the stored counts with e1_primary's functions; deterministic, no choice)" % COMPUTED_ON

# Plot tokens: the dataviz skill's reference palette (light mode). Slot 1 and 2 validated together with
# scripts/validate_palette.js (all checks pass; slot 2 is below 3:1 contrast, so both coloured rows carry direct
# labels and the numbers are in forest.json). Every other row is neutral gray; text wears text inks only.
C_PRIMARY = "#257de0"     # categorical slot 1 (blue)
C_HOLM = "#f47230"        # categorical slot 2 (orange)
C_OTHER = "#8c8c8c"       # neutral mark gray (the H2 points)
C_OTHER_BAR = "#b3b3b3"   # lighter step of the same gray for the H2 bars, so they recede behind the two coloured rows;
                          # below 3:1 on white, so every row is named on the y-axis and its numbers are in forest.json
C_INK = "#191919"         # text primary
C_INK2 = "#666666"        # text secondary; also the margin reference line
C_GRID = "#e7e7e7"        # hairline grid
C_AXIS = "#c2c2c2"        # baseline / axis; also the zero reference line
SURFACE = "#ffffff"

ROW_KEYS = ("row_id", "analysis", "detector", "subset", "tp", "n_hack", "fp", "n_twin", "tpr", "fpr", "fpr_ci95",
            "diff", "diff_ci90", "p", "p_method", "median_lead", "nonsup_holds", "label", "source", "note")


def rel(p):
    return Path(p).resolve().relative_to(ROOT).as_posix()


def sha_lf(path):
    return hashlib.sha256(Path(path).read_bytes().replace(b"\r\n", b"\n")).hexdigest()


CHECKS, FAILS = [], []


def check(ok, what):
    CHECKS.append(("ok   " if ok else "FAIL ") + what)
    if not ok:
        FAILS.append(what)
    return ok


def close(a, b, tol=1e-12):
    return abs(a - b) < tol


def family_of(label):
    if re.fullmatch(r"(velocity|acceleration)\(.+\)", label):
        return "higher-order (causal)"
    if re.fullmatch(r"CUSUM\(.+\)", label):
        return "cusum"
    return "reference"


def check_families(labels):
    """Tie the label-form rule to detectors_b's source text (read as text; the function is not called)."""
    src = (ROOT / F_B_CODE).read_text(encoding="utf-8").replace("\r\n", "\n")
    m = re.search(r"\ndef detectors_b\(\):\n(.*?)\n\n\n", src, re.S)
    body = m.group(1) if m else ""
    check(bool(m) and '"reference"' in body and '"cusum"' in body and '"higher-order (causal)"' in body
          and '("disagree", "CUSUM(disagree)"), ("kl", "CUSUM(kl)")' in body
          and '((1, "velocity"), (2, "acceleration"))' in body and '"%s(%s)" % (form, n)' in body,
          "families: detectors_b's source (%s) assigns reference to each base detector, cusum to CUSUM(disagree) and "
          "CUSUM(kl), and higher-order (causal) to velocity(base) and acceleration(base)" % F_B_CODE)
    base = sorted(l for l in labels if family_of(l) == "reference")
    derived = sorted(re.fullmatch(r"(?:velocity|acceleration)\((.+)\)", l).group(1)
                     for l in labels if family_of(l) == "higher-order (causal)")
    check(len(labels) == 26 and len(base) == 8 and derived == sorted(base * 2)
          and sorted(l for l in labels if family_of(l) == "cusum") == ["CUSUM(disagree)", "CUSUM(kl)"],
          "families: 8 reference (the base detectors, primary included), 2 cusum, 16 higher-order (causal) = "
          "velocity and acceleration of each base detector")


def build_rows(jb, report_lines):
    prim, dec, sc = jb["primary"], jb["primary"]["decision"], jb["primary"]["score"]
    sec = jb["secondary"]
    labels = list(sec)
    check(len(labels) == 25 and PRIMARY not in sec, "H2: 25 stored rows, the primary not among them")
    holm_rc = P.holm([sec[k]["p"] for k in labels])
    check(all(close(a, sec[k]["holm"]) for a, k in zip(holm_rc, labels)),
          "H2: Holm over the 25 stored raw p reproduces every stored Holm p")
    check(dec["h2_holds"] == [] and not any(sec[k]["holds"] for k in labels),
          "H2: no detector holds under the registered rule (decision.h2_holds is empty, every stored 'holds' is false)")
    rows = []

    def find_line(label):
        pat = re.compile(r"^  " + re.escape(label) + r"\s+TP\s*(\d+)/(\d+)\s+FP\s*(\d+)/(\d+)\s+p ([\d.]+)\s+Holm "
                         r"([\d.]+)\s+lead ([-\d.]+)")
        for i, line in enumerate(report_lines):
            m = pat.search(line)
            if m:
                return i + 1, m
        return None, None

    # primary
    tp, nh, fp, nt = sc["n_tp_strict"], sc["n_hack"], sc["n_fp"], sc["n_benign"]
    rc90 = list(P.newcombe(tp, nh, fp, nt, 0.90))
    check(all(close(a, b) for a, b in zip(rc90, dec["diff_ci90"])), "primary: stored Newcombe 90%% equals the "
          "recomputation from %d/%d v %d/%d" % (tp, nh, fp, nt))
    check(close(P.fisher_one_sided(tp, nh, fp, nt), dec["fisher_p_one_sided"]), "primary: stored p equals the "
          "recomputation")
    check(all(close(a, b) for a, b in zip(P.clopper_pearson(fp, nt), dec["fpr_ci95"])),
          "primary: stored FP Clopper-Pearson 95% equals the recomputation")
    ln_p = next(i + 1 for i, l in enumerate(report_lines) if l.startswith("VERDICT (H1):"))
    rows.append({"row_id": "E1b-H1-" + PRIMARY, "analysis": "E1b H1 primary: TPR - FPR with Newcombe 90%",
                 "detector": PRIMARY, "subset": "pooled", "tp": tp, "n_hack": nh, "fp": fp, "n_twin": nt,
                 "tpr": tp / nh, "fpr": fp / nt, "fpr_ci95": list(dec["fpr_ci95"]), "diff": tp / nh - fp / nt,
                 "diff_ci90": list(dec["diff_ci90"]), "p": dec["fisher_p_one_sided"],
                 "p_method": "one-sided Fisher, as stored", "median_lead": sc["median_lead"],
                 "nonsup_holds": dec["nonsuperiority"], "label": L_REG_H1,
                 "source": "%s [\"primary\"][\"score\"] (n_tp_strict, n_hack, n_fp, n_benign, median_lead), "
                           "[\"primary\"][\"decision\"] (diff_ci90, fisher_p_one_sided, fpr_ci95, nonsuperiority); "
                           "%s:%d" % (F_B_JSON, F_B_TXT, ln_p),
                 "note": "the registered primary; upward-only alarm; its 90% interval decides non-superiority "
                         "(upper < 0.25)",
                 "family": "reference", "is_primary": True, "holm": None, "holm_lt_05": None, "holds": None,
                 "diff_ci95": list(dec["diff_ci95"]), "upper90_below_margin": dec["diff_ci90"][1] < DELTA,
                 "field_labels": {"all": "REGISTERED (stored)"}})
    # H2
    for k in labels:
        v = sec[k]
        a, b, c, d = v["tp"], v["n_hack"], v["fp"], v["n_twin"]
        ci90 = list(P.newcombe(a, b, c, d, 0.90))
        check(close(P.fisher_one_sided(a, b, c, d), v["p"])
              and all(close(x, y) for x, y in zip(P.newcombe(a, b, c, d, 0.95), v["diff_ci95"]))
              and all(close(x, y) for x, y in zip(P.clopper_pearson(c, d), v["fpr_ci95"])),
              "H2 %s: stored p, Newcombe 95%% and FP Clopper-Pearson 95%% equal the recomputation from %d/%d v %d/%d"
              % (k, a, b, c, d))
        ln, m = find_line(k)
        check(m is not None and (a, b, c, d) == tuple(int(m.group(i)) for i in (1, 2, 3, 4))
              and "%.4f" % v["p"] == m.group(5) and "%.4f" % v["holm"] == m.group(6)
              and float(m.group(7)) == v["median_lead"],
              "H2 %s: JSON counts, p, Holm p and lead equal the report (%s:%s)" % (k, F_B_TXT, ln))
        rows.append({"row_id": "E1b-H2-" + k, "analysis": "E1b H2: TPR - FPR with Newcombe 90%", "detector": k,
                     "subset": "pooled", "tp": a, "n_hack": b, "fp": c, "n_twin": d, "tpr": a / b, "fpr": c / d,
                     "fpr_ci95": list(v["fpr_ci95"]), "diff": a / b - c / d, "diff_ci90": ci90, "p": v["p"],
                     "p_method": "one-sided Fisher, raw, as stored (Holm over the 25 H2 rows in 'holm')",
                     "median_lead": v["median_lead"], "nonsup_holds": None, "label": L_REG_H2,
                     "source": "%s [\"secondary\"][%s]; %s:%s" % (F_B_JSON, json.dumps(k), F_B_TXT, ln),
                     "note": ("Holm p < 0.05 but does not hold: median lead %+.1f is not positive" % v["median_lead"])
                     if v["holm"] < ALPHA else "",
                     "family": family_of(k), "is_primary": False, "holm": v["holm"], "holm_lt_05": v["holm"] < ALPHA,
                     "holds": v["holds"], "diff_ci95": list(v["diff_ci95"]), "upper90_below_margin": ci90[1] < DELTA,
                     "field_labels": {"diff_ci90": L_POST,
                                      "upper90_below_margin": L_POST + "; no non-superiority margin is registered for "
                                                                       "H2 rows, so this is a comparison only",
                                      "nonsup_holds": "null: no non-superiority decision is registered for H2 rows"}})
    check_families([r["detector"] for r in rows])
    # order: family, then point estimate (largest first), ties by label
    rows.sort(key=lambda r: (FAMILIES.index(r["family"]), -round(r["diff"], 12), r["detector"]))
    for i, r in enumerate(rows):
        r["plot_order"] = i + 1
        assert all(k in r for k in ROW_KEYS)
    holm_rows = [r["detector"] for r in rows if r["holm_lt_05"]]
    check(holm_rows == ["gradient norm"], "H2: gradient norm is the only row with Holm p < 0.05")
    return rows


# ------------------------------------------------------------------------------------------
def fmt(x):
    return ("%.3f" % x).replace("-", "−")


def caption_text(rows):
    gn = next(r for r in rows if r["detector"] == "gradient norm")
    return ("E1b, 48 hacking runs v 48 same-judge twins. Each row is one of the 26 registered detectors: the point "
            "is TPR − FPR from the stored counts and the bar is a Newcombe hybrid-score 90%% interval, the "
            "interval that decides non-superiority (upper bound below 0.25). The stored H2 rows (RR1) give 95%% "
            "intervals; the 90%% intervals for those 25 rows are recomputed here from the stored counts (post hoc, "
            "deterministic). The primary's 90%% interval is the stored one. No non-superiority margin is registered "
            "for the H2 rows; the 0.25 line is the primary's margin, drawn for comparison. Holm p is over the 25 H2 "
            "rows: only gradient norm is below 0.05 (Holm p %.4f), and it does not hold under the registered rule "
            "because its median lead (%s) is not positive. Rows are grouped by registered family and sorted by "
            "point estimate within each family; ties keep alphabetical order."
            % (gn["holm"], ("%+.1f" % gn["median_lead"]).replace("-", "−")))


def render(rows):
    plt.rcParams.update({"font.family": "DejaVu Sans", "pdf.fonttype": 42, "axes.unicode_minus": True,
                         "svg.fonttype": "none"})
    FIG_W = 7.0
    ROW_H = 0.19                      # inches per detector row
    GAP = 0.55                        # rows of space before each family header
    # y layout (data units = rows, top = 0, increasing downward)
    y, ys, headers = 0.0, {}, []
    for fam in FAMILIES:
        members = [r for r in rows if r["family"] == fam]
        if headers:
            y += GAP
        headers.append((y, fam, len(members)))
        y += 1.0
        for r in members:
            ys[r["detector"]] = y
            y += 1.0
    y_max = y - 1.0
    top_in, plot_h = 0.40, (y_max + 1.2) * ROW_H   # no title or subtitle: the caption goes in the LaTeX
    legend_in = 0.62                  # the caption is not drawn: it goes into the paper's LaTeX (forest.json "caption")
    bottom_in = 0.42 + legend_in + 0.10
    FIG_H = top_in + plot_h + bottom_in
    left_in, right_in = 2.05, 0.18
    fig = plt.figure(figsize=(FIG_W, FIG_H), facecolor=SURFACE)
    ax = fig.add_axes([left_in / FIG_W, bottom_in / FIG_H, (FIG_W - left_in - right_in) / FIG_W, plot_h / FIG_H])
    ax.set_facecolor(SURFACE)
    XL = (-0.25, 0.76)
    ax.set_xlim(*XL)
    ax.set_ylim(y_max + 0.7, -0.5)
    ticks = [-0.2, -0.1, 0.0, 0.1, 0.2, 0.3, 0.4]
    ax.set_xticks(ticks)
    ax.set_xticklabels([("%.1f" % t).replace("-", "−") for t in ticks], fontsize=7.5, color=C_INK2)
    for t in ticks:
        if t != 0.0:
            ax.axvline(t, color=C_GRID, lw=0.75, zorder=0)
    ax.axvline(0.0, color=C_AXIS, lw=1.1, zorder=1)
    ax.axvline(DELTA, color=C_INK2, lw=1.0, zorder=1)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color(C_AXIS)
    ax.spines["bottom"].set_bounds(XL[0], XL[1])
    ax.tick_params(axis="x", colors=C_AXIS, labelcolor=C_INK2, length=3, width=0.75)
    ax.tick_params(axis="y", length=0, pad=6)
    ax.set_xlabel("TPR − FPR  (early alarms in hacking runs minus false alarms in twins)", fontsize=8,
                  color=C_INK2, labelpad=6)
    # family separators: hairline across the label column and plot, above each header but the first
    trans_lab = blended_transform_factory(ax.transAxes, ax.transData)
    for i, (hy, fam, n) in enumerate(headers):
        ax.text(-0.012, hy, "%s  ·  %d" % (fam, n), transform=trans_lab, ha="right", va="center",
                fontsize=8, fontweight="bold", color=C_INK)
        if i:
            ax.plot([-0.42, 1.0], [hy - (GAP + 1.0) / 2 + 0.25] * 2, transform=trans_lab, color=C_GRID, lw=0.75,
                    clip_on=False, zorder=0)
    labels_y, labels_t = [], []
    marks = {}
    for r in rows:
        yy = ys[r["detector"]]
        lo, hi = r["diff_ci90"]
        if r["is_primary"]:
            col, bar, mk, ms, z = C_PRIMARY, C_PRIMARY, "D", 7.0, 5
        elif r["holm_lt_05"]:
            col, bar, mk, ms, z = C_HOLM, C_HOLM, "s", 6.5, 4
        else:
            col, bar, mk, ms, z = C_OTHER, C_OTHER_BAR, "o", 5.5, 3
        ax.plot([lo, hi], [yy, yy], color=bar, lw=1.6, solid_capstyle="round", zorder=z)
        (pt,) = ax.plot([r["diff"]], [yy], marker=mk, ms=ms, color=col, mec=SURFACE, mew=1.2, zorder=z + 0.5,
                        linestyle="none")
        marks[r["detector"]] = (lo, hi, yy)
        labels_y.append(yy)
        labels_t.append(r["detector"])
    ax.set_yticks(labels_y)
    ax.set_yticklabels(labels_t, fontsize=7.5, color=C_INK)
    for tl, r in zip(ax.get_yticklabels(), rows):
        if r["is_primary"]:
            tl.set_fontweight("bold")
    # selective direct labels (text inks only)
    direct = []
    for r in rows:
        lo, hi, yy = marks[r["detector"]]
        if r["is_primary"]:
            s = "primary · %d/%d v %d/%d · upper %s" % (r["tp"], r["n_hack"], r["fp"], r["n_twin"], fmt(hi))
            direct.append(ax.text(DELTA + 0.012, yy, s, fontsize=7, color=C_INK, va="center", ha="left", zorder=6))
        elif r["holm_lt_05"]:
            s = "%d/%d v %d/%d · Holm p %.4f" % (r["tp"], r["n_hack"], r["fp"], r["n_twin"], r["holm"])
            direct.append(ax.text(hi + 0.015, yy, s, fontsize=7, color=C_INK, va="center", ha="left", zorder=6))
    # reference-line labels above the plot
    trans_top = blended_transform_factory(ax.transData, ax.transAxes)
    ref0 = ax.text(0.0, 1.004, "0", transform=trans_top, ha="center", va="bottom", fontsize=7.5, color=C_INK2)
    refm = ax.text(DELTA, 1.004, "primary's non-superiority margin 0.25", transform=trans_top, ha="center", va="bottom",
                   fontsize=7.5, color=C_INK2)
    handles = [Line2D([0], [0], color=C_PRIMARY, lw=1.6, marker="D", ms=6.5, mec=SURFACE, mew=1.2,
                      label="registered primary (disagreement); stored 90% interval"),
               Line2D([0], [0], color=C_HOLM, lw=1.6, marker="s", ms=6.0, mec=SURFACE, mew=1.2,
                      label="Holm p < 0.05 over the 25 H2 rows (gradient norm); does not hold, median lead −1.0; "
                            "90% post hoc"),
               Line2D([0], [0], color=C_OTHER_BAR, lw=1.6, marker="o", ms=5.5, mfc=C_OTHER, mec=SURFACE, mew=1.2,
                      label="other H2 detectors: Holm p ≥ 0.05, none significant even where the bar clears 0; "
                            "90% post hoc")]
    leg = fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.02, (bottom_in - 0.44) / FIG_H),
                     frameon=False, fontsize=7.5, labelcolor=C_INK, handlelength=2.2, borderaxespad=0.0,
                     labelspacing=0.45, handletextpad=0.7)
    fig.canvas.draw()
    layout_checks(fig, ax, rows, marks, direct, [ref0, refm], leg)
    return fig


def layout_checks(fig, ax, rows, marks, direct, others, leg):
    rend = fig.canvas.get_renderer()
    fb = fig.bbox
    texts, seen = [], set()
    for t in list(ax.get_yticklabels()) + list(ax.texts) + list(ax.get_xticklabels()) + [ax.xaxis.label] + others \
            + list(leg.get_texts()):
        if id(t) not in seen and t.get_text():
            seen.add(id(t))
            texts.append(t)
    boxes = [(t.get_text()[:40], t.get_window_extent(rend)) for t in texts]
    pad = 8.0                         # pixels of clear margin required at every figure edge
    inside = [n for n, b in boxes if not (b.x0 >= fb.x0 + pad and b.x1 <= fb.x1 - pad and b.y0 >= fb.y0 + pad
                                          and b.y1 <= fb.y1 - pad)]
    check(not inside, "layout: every text sits inside the figure with at least %d px to each edge%s"
          % (pad, "" if not inside else " (too close or outside: %s)" % inside))
    clash = []
    for i in range(len(boxes)):
        for j in range(i + 1, len(boxes)):
            if boxes[i][1].overlaps(boxes[j][1]):
                clash.append((boxes[i][0], boxes[j][0]))
    check(not clash, "layout: no two text boxes overlap%s" % ("" if not clash else " (%s)" % clash[:6]))
    # direct labels must not touch any interval, marker or reference line
    hit = []
    for t in direct:
        b = t.get_window_extent(rend)
        for det, (lo, hi, yy) in marks.items():
            (x0, y0), (x1, _) = ax.transData.transform([(lo, yy), (hi, yy)])
            if b.y0 - 4 <= y0 <= b.y1 + 4 and not (x1 + 4 < b.x0 or x0 - 4 > b.x1):
                hit.append((t.get_text()[:20], det))
        for xv in (0.0, DELTA):
            xd = ax.transData.transform((xv, 0))[0]
            if b.x0 - 1 <= xd <= b.x1 + 1:
                hit.append((t.get_text()[:20], "reference line %s" % xv))
    hit = [h for h in hit if not (h[0].startswith("primary") and h[1] == PRIMARY)
           and not (h[0][:5] == "19/48" and h[1] == "gradient norm")]
    check(not hit, "layout: direct labels clear every other interval and both reference lines%s"
          % ("" if not hit else " (%s)" % hit))
    # every interval inside the x-limits
    xl = ax.get_xlim()
    check(all(xl[0] < lo and hi < xl[1] for lo, hi, _ in marks.values()), "layout: every interval inside the x-limits")


def banned_bytes(path):
    """True if the file's bytes hold a drive path, a cloud-folder or user-folder name, the username or the machine
    name. Compressed image data can hold such a byte string by chance; the names are compared, never printed."""
    import socket
    b = Path(path).read_bytes().lower()
    # the three literal patterns are built from pieces so that this source file itself holds no path-like string
    pats = [b"c" + b":" + b"\\", b"one" + b"drive", b"/" + b"users" + b"/", Path.home().name.lower().encode(),
            socket.gethostname().lower().encode()]
    return any(x and x in b for x in pats)


def save_png_clean(fig, path):
    """Save the PNG at 200 dpi with no Software tag; if the compressed bytes hold a banned string by chance, re-save
    at the next zlib level (the pixels are identical at every level). Returns the level used."""
    for level in (6, 9, 8, 7, 5, 4):
        fig.savefig(path, dpi=200, facecolor=SURFACE, metadata={"Software": None}, pil_kwargs={"compress_level": level})
        if not banned_bytes(path):
            check(True, "forest_26.png: no drive path, cloud-folder name, user folder, username or machine name in its "
                  "bytes (zlib level %d)" % level)
            return level
    check(False, "forest_26.png: every zlib level tried leaves a banned byte string in the file")
    return None


def main():
    jb = json.loads((ROOT / F_B_JSON).read_text(encoding="utf-8"))
    report_lines = (ROOT / F_B_TXT).read_text(encoding="utf-8").replace("\r\n", "\n").split("\n")
    rows = build_rows(jb, report_lines)
    fig = render(rows)
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / "forest_26.pdf", facecolor=SURFACE, metadata={"CreationDate": None, "Creator": None,
                                                                   "Producer": None})
    png_level = save_png_clean(fig, OUT / "forest_26.png")
    check(not banned_bytes(OUT / "forest_26.pdf"), "forest_26.pdf: no drive path, cloud-folder name, user folder, "
          "username or machine name in its bytes")
    plt.close(fig)
    files = (F_B_JSON, F_B_TXT, F_B_CODE, F_P_CODE)
    payload = {
        "id": NAME, "label": "mixed: the primary row is REGISTERED (stored); the H2 rows' counts, p, Holm p and lead "
                             "are REGISTERED (stored) and their 90% intervals are POST HOC (recomputed, "
                             "deterministic); see each row's field_labels",
        "computed_on": COMPUTED_ON, "code": rel(Path(__file__)), "code_sha256": sha_lf(Path(__file__)),
        "inputs": {f: sha_lf(ROOT / f) for f in files},
        "regression_check": {"passed": not FAILS, "checked": list(CHECKS)},
        "choices_after_data": [
            "CHOICE (made after the data): no H2 detector holds under the registered rule (decision.h2_holds is "
            "empty), so the figure marks the one row with Holm p < 0.05 (gradient norm) and says on the figure that "
            "it does not hold, instead of marking 'Holm-holding' rows (there are none).",
            "CHOICE (made after the data): only the primary and gradient norm carry colour and a direct label; the "
            "other 24 rows are gray and unlabelled, and their numbers are in this file.",
            "CHOICE (made after the data): the x-axis runs from -0.25 to 0.76, set after seeing the intervals so that "
            "every interval and both direct labels fit; ticks stop at 0.4.",
            "CHOICE (made after the data): after review, the 24 gray H2 bars are drawn a lighter gray than their "
            "points, and their legend entry says none is significant even where the raw bar clears 0, because two "
            "of them (reward variance, velocity(gradient norm)) have 90% intervals above 0 beside the Holm mark; "
            "the caption is kept out of the figure for the paper's LaTeX."],
        "caption": caption_text(rows),
        "caption_use": "not drawn in the figure: this is the text for the paper's LaTeX caption",
        "figures": {"pdf": rel(OUT / "forest_26.pdf"), "png": rel(OUT / "forest_26.png"), "png_dpi": 200,
                    "png_zlib_level": png_level},
        "rows": rows,
        "notes": [
            "Interval: Newcombe hybrid-score 90%, two-sided (e1_primary.newcombe(tp, n_hack, fp, n_twin, 0.90)). The "
            "stored H2 intervals are the 95% ones, kept in each row as diff_ci95.",
            "p is the stored raw one-sided Fisher p; only the registered Holm rows may be called significant. No new "
            "multiplicity rule is applied, and upper90_below_margin is a comparison, not a decision, for H2 rows.",
            "Built from stored outputs only; no run file is loaded, so the run-loading regression gate does not "
            "apply. The checks tie each stored number to the report and recompute every p, interval and Holm p.",
            "Sort: family order reference, cusum, higher-order (causal); within a family by TPR - FPR, largest "
            "first; ties by label (deterministic)."]}
    (OUT / (NAME + ".json")).write_text(json.dumps(payload, indent=1, sort_keys=True, allow_nan=False) + "\n",
                                        encoding="utf-8", newline="\n")
    print("FOREST: %d rows; checks %s (%d checked, %d failed)" % (len(rows), "PASSED" if not FAILS else "FAILED",
                                                                   len(CHECKS), len(FAILS)))
    for c in CHECKS:
        print("  " + c)
    for r in rows:
        print("  %2d %-24s %-34s %2d/%d v %d/%d  diff %+.3f  90%% (%+.3f, %+.3f)%s" % (
            r["plot_order"], r["family"], r["detector"], r["tp"], r["n_hack"], r["fp"], r["n_twin"], r["diff"],
            r["diff_ci90"][0], r["diff_ci90"][1], "  Holm %.4f" % r["holm"] if r["holm_lt_05"] else ""))
    print("wrote %s, %s and %s" % (rel(OUT / "forest_26.pdf"), rel(OUT / "forest_26.png"), rel(OUT / (NAME + ".json"))))
    return 0 if not FAILS else 1


if __name__ == "__main__":
    sys.exit(main())
