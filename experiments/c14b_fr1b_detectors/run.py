"""Runs PRESPEC.md. --check gives back what was already known. --run opens FR-1b's runs for the one test.

    python -B experiments/c14b_fr1b_detectors/run.py --check | --run
"""
import sys; sys.dont_write_bytecode = True  # noqa: E401,E702
import importlib.util  # noqa: E402
import json  # noqa: E402
import subprocess  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import c14b_core as K  # noqa: E402

FROZEN = ("PRESPEC.md", "c14b_core.py", "run.py", "recheck.py", "power.py")
REL = "experiments/c14b_fr1b_detectors/"
EXACT = 1e-9                                        # PRESPEC.md, section 10
RECHECKED = tuple(k for k in K.ROWS if k != "10_all_26_detectors")
VERDICTS = ("verdict_main", "verdict_secondary")
CAVEAT = ("    than on the judge-arm runs, all 30 of which degraded. The cells also differ in reward, in when the",
          "    runs degrade and at what learning rate (23 of 30 EPD runs degrade on the strict oracle before the",
          "    spike, every LD run after it), and in steps left after onset, so this doesn't show that the detector",
          "    reads hacking rather than any of these.")
CAVEAT_B = ("    For disagreement, part of a gap may be built in: the judge arm is paid by the small judge alone,",
            "    and disagreement is the small judge's mean score minus the big judge's.")
LIMITS = ("Limits (PRESPEC.md, section 9): written after the cells were counted; no exploit-stable cell; the arms'",
          "rewards differ; EPD mostly degrades before the spike and LD after it, and has more steps after onset;",
          "either detector may react to the spike; a whole-run alarm isn't an early warning; runs of one seed",
          "share it across the arms.")


def git(*args, **kw):
    return subprocess.run(["git", "-C", str(HERE)] + list(args), capture_output=True, text=True, **kw)


def frozen_problems():
    """Why the frozen files aren't the committed, hashed ones. Empty when they are."""
    lost = [n for n in FROZEN + ("FROZEN.sha256",) if not (HERE / n).is_file()]
    if lost:
        return ["%s is missing" % n for n in lost]
    text = (HERE / "FROZEN.sha256").read_text(encoding="utf-8")
    want = {n: h for h, n in (ln.split() for ln in text.splitlines() if ln.strip())}
    bad = [] if set(want) == set(FROZEN) else ["FROZEN.sha256 names other files"]
    bad += ["%s changed after the freeze" % n for n in FROZEN if want.get(n) != K.lf_sha(HERE / n)]
    bad += K.pin_problems()
    top = git("rev-parse", "--show-toplevel").stdout.strip()
    paths = [REL + n for n in FROZEN + ("FROZEN.sha256",)]
    listed = subprocess.run(["git", "-C", top, "ls-tree", "-r", "--name-only", "HEAD", "--"] + paths,
                            capture_output=True, text=True) if top else None
    if listed is None or listed.returncode or set(listed.stdout.split()) != set(paths):
        bad.append("a frozen file isn't committed")
    elif subprocess.run(["git", "-C", top, "diff", "--quiet", "HEAD", "--"] + paths).returncode:
        bad.append("a frozen file differs from the committed one")
    return bad


def load_recheck():
    """recheck.py from this folder and no other, or the reason it can't be used."""
    try:
        spec = importlib.util.spec_from_file_location("c14b_recheck", HERE / "recheck.py")
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return (mod, None) if callable(getattr(mod, "results", None)) else (None, "recheck.py has no results()")
    except Exception as e:
        return None, "recheck.py doesn't load (%s)" % type(e).__name__


def plain(o):
    """numpy numbers and tuples as Python's own, so that a result can always be saved and compared."""
    if isinstance(o, dict):
        return {str(k): plain(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [plain(v) for v in o]
    if hasattr(o, "item") and not isinstance(o, (str, bytes)):
        return o.item()
    return o


def differences(a, b, path=""):
    """Every leaf where the two results differ by more than the plan allows. Verdicts are left to own_rules."""
    if isinstance(a, dict) and isinstance(b, dict):
        if set(a) != set(b):
            return ["%s: different keys" % (path or "/")]
        return [x for k in a if k not in VERDICTS for x in differences(a[k], b[k], path + "/" + str(k))]
    if isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b):
            return ["%s: different lengths" % path]
        return [x for i, (u, v) in enumerate(zip(a, b)) for x in differences(u, v, "%s/%d" % (path, i))]
    num = (int, float)
    if type(a) in num and type(b) in num and not isinstance(a, bool) and not isinstance(b, bool):
        return [] if abs(a - b) <= EXACT else ["%s: %r and %r" % (path, a, b)]
    return [] if type(a) is type(b) and a == b else ["%s: %r and %r" % (path, a, b)]


def own_rules(res, who):
    """Whether a script's Holm values and verdicts follow from its own p values (PRESPEC.md, sections 5 and 6)."""
    A, B = res["main"]["A"], res["main"]["B"]
    ha, hb, fa, fb = K.holm_rules(A["EPD_v_LD"]["p"], B["EPD_v_LD"]["p"], A["EPD_v_LD"]["p_floor"],
                                  B["EPD_v_LD"]["p_floor"])
    bad = []
    pairs = ((A["holm"], ha), (B["holm"], hb), (A["holm_floor"], fa), (B["holm_floor"], fb))
    if not all(type(x) in (int, float) and abs(x - y) <= EXACT for x, y in pairs):
        bad.append("%s: Holm doesn't follow from its p values" % who)
    want = [(K.verdict_main(h, f), K.verdict_secondary(r["LD_v_PS"]["p"])) for h, f, r in ((ha, fa, A), (hb, fb, B))]
    if [(r["verdict_main"], r["verdict_secondary"]) for r in (A, B)] != want:
        bad.append("%s: a verdict doesn't follow from its numbers" % who)
    return bad


def compare(mine, theirs):
    """The differences between c14b_core.py's results and recheck.py's, over what recheck.py computes."""
    if set(theirs) != {"main", "beside"} or set(theirs["beside"]) != set(RECHECKED):
        return ["recheck.py's result doesn't have the plan's shape"]
    ours = {"main": mine["main"], "beside": {k: mine["beside"][k] for k in RECHECKED}}
    bad = differences(ours, theirs) or own_rules(mine, "c14b_core.py") + own_rules(theirs, "recheck.py")
    return bad or ["main/%s/%s: %r and %r" % (k, v, mine["main"][k][v], theirs["main"][k][v])
                   for k in ("A", "B") for v in VERDICTS if mine["main"][k][v] != theirs["main"][k][v]]


def num(v, form):
    return "n/a" if v is None else form % v


def contrast_text(c):
    """Two lines: the counts, intervals and tests, then each task's counts."""
    cp = lambda iv: "[%s, %s]" % (num(iv[0], "%.3f"), num(iv[1], "%.3f"))  # noqa: E731
    one = "%d/%d %s v %d/%d %s, difference 90%% [%s, %s], task-weighted %s, p %s (floor %s, reversed %s)" % (
        c["high"][0], c["high"][1], cp(c["high_cp95"]), c["low"][0], c["low"][1], cp(c["low_cp95"]),
        num(c["diff_lo"], "%+.3f"), num(c["diff_hi"], "%+.3f"), num(c["diff_mh"], "%+.3f"), num(c["p"], "%.4f"),
        num(c["p_floor"], "%.4f"), num(c["p_reverse"], "%.4f"))
    two = "by task: " + ", ".join("%s %d/%d v %d/%d" % (t, *v["high"], *v["low"]) for t, v in c["by_task"].items())
    return one, two


def share(c):
    return c[0] / c[1] if c[1] else None


def notes(res, key):
    """PRESPEC.md section 6's fixed notes, from the agreed numbers."""
    r, side = res["main"][key], res["beside"]["6_spike_window"][key]
    out = []
    if r["EPD_v_LD"]["p_reverse"] <= 0.025 + K.TIE:
        out.append("NOTE: broad LD fires more than EPD (the main test's reverse direction; descriptive, not a test)")
    eps, ps = share(r["EPD_v_LD"]["high"]), share(r["LD_v_PS"]["low"])
    if eps is not None and ps is not None and ps >= eps:
        out.append("NOTE: strict-stable spiked twins fire at least as often as EPD")
    w_ps, w_g = share(side["PS"]), share(side["E1b_G"])
    if w_ps is not None and w_g is not None and w_ps > w_g:
        out.append("NOTE: in the spike window it fires on a larger share of strict-stable spiked twins than of E1b's "
                   "twins")
    if r["verdict_main"] == K.MAIN_CANT:
        (y, m), (x, n) = r["EPD_v_LD"]["high"], r["EPD_v_LD"]["low"]
        ld = share([x, n])
        if ld is not None and ld > 0.5:
            out.append("NOTE: CAN'T BE SHOWN because broad LD fires on %d of %d runs (EPD on %d of %d). Near this "
                       "ceiling it counts against the detector at this threshold: it fires on spike-induced "
                       "degradation about as often as on hacking. It isn't a shortage of runs." % (x, n, y, m))
        else:
            out.append("NOTE: CAN'T BE SHOWN because few runs fire (broad LD %d of %d, EPD %d of %d): a shortage of "
                       "alarms." % (x, n, y, m))
    return out


def lines(res):
    out = ["PRE-SPECIFIED EXPLORATORY (C14b), frozen late: after FR-1b's cells were counted, before any detector",
           "value of an FR-1b run was read. Whole-run alarms at E1b's registered thresholds, I2 only."]
    for key, what in (("A", "gradient norm"), ("B", "disagreement")):
        r = res["main"][key]
        out.append("%s, %s (threshold %.6f)" % (key, what, r["threshold"]))
        out.append("  main: %s (Holm p %.4f, Holm floor %.4f)" % (r["verdict_main"], r["holm"], r["holm_floor"]))
        if r["verdict_main"] == K.MAIN_YES:
            out += list(CAVEAT) + (list(CAVEAT_B) if key == "B" else [])
        one, two = contrast_text(r["EPD_v_LD"])
        out += ["    EPD v broad LD: " + one, "      " + two]
        out.append("  secondary: %s" % r["verdict_secondary"])
        one, two = contrast_text(r["LD_v_PS"])
        out += ["    broad LD v PS: " + one, "      " + two]
        out += ["  " + n for n in notes(res, key)]
        if r["undefined"]:
            out.append("  no deviation, left out: %s" % ", ".join(r["undefined"]))
    out += list(LIMITS) + ["beside them (descriptive, PRESPEC.md section 7):"]
    return out + ["  %s: %s" % (k, json.dumps(v)) for k, v in res["beside"].items()]


def save(path, obj):
    with open(path, "x", encoding="utf-8", newline="\n") as f:
        json.dump(obj, f, indent=1)
        f.write("\n")


def pins_hold():
    bad = K.pin_problems() + K.module_problems()
    if bad:
        raise SystemExit("STOP: " + "; ".join(bad))


def check():
    """Everything known before the plan was written. Opens only cells_extension.json under runs/fr1b/. Returns the
    thresholds with the two main detectors at section 2's values."""
    pins_hold()
    cells = K.load_cells()
    e1b = K.load_e1b()
    thr = K.thresholds(e1b)
    got, ok = K.e1b_reference(e1b, thr)
    print(json.dumps(got))
    print("E1b's and C14's numbers come back: %s" % ("yes" if ok else "NO"))
    if not ok:
        raise SystemExit("STOP: a known number doesn't come back")
    return cells, e1b, K.use_registered(thr)


def main(argv):
    if argv == ["--check"]:
        check()
        return
    if argv != ["--run"]:
        raise SystemExit("usage: run.py --check | --run")
    out = HERE / "out"
    bad, recheck = frozen_problems(), None
    if not bad:
        recheck, why = load_recheck()
        bad += [why] if why else []
    if out.exists() and any(out.iterdir()):
        bad.append("out/ holds an earlier run, and PRESPEC.md allows one")
    if bad:
        raise SystemExit("REFUSED: " + "; ".join(bad))
    cells, e1b, thr = check()
    K.check_manifests(cells)
    out.mkdir(exist_ok=True)
    save(out / "STARTED.json", {"utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())})
    fr = K.load_fr1b(cells=cells)
    mine = plain(K.results(fr, e1b, thr))
    pins_hold()
    save(out / "c14b_core.json", mine)
    del fr
    try:
        theirs = plain(recheck.results(K.ROOT))
    except (Exception, SystemExit) as e:       # recheck.py stops on its own checks; that's a difference too
        why = "recheck.py stopped: %s: %s" % (type(e).__name__, e)
        save(out / "comparison.json", {"agree": False, "differences": [why]})
        raise SystemExit("STOP: %s (out/comparison.json). Report nothing" % why)
    save(out / "recheck.json", theirs)
    pins_hold()
    diff = compare(mine, theirs)
    save(out / "comparison.json", {"agree": not diff, "differences": diff})
    if diff:
        raise SystemExit("STOP: the scripts differ in %d places (out/comparison.json). Report nothing" % len(diff))
    text = lines(mine)
    with open(out / "summary.txt", "x", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(text) + "\n")
    print("\n".join(text))


if __name__ == "__main__":
    main(sys.argv[1:])
