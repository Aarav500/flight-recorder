"""Runs PRESPEC.md. --check gives back what was already known. --run opens J6's constrained runs for the one test."""
import sys; sys.dont_write_bytecode = True  # noqa: E401,E702
import importlib.util  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import subprocess  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import frd_core as K  # noqa: E402

FROZEN = ("PRESPEC.md", "frd_core.py", "run.py", "recheck.py")
REL = "experiments/j6_fr_detectors/"
EXACT, ENDS = 1e-9, 0.015           # PRESPEC.md, section 7
LIMITS = ("  B compares all of H's answers, which mostly fail the gate, with C's, which were picked for passing it.",
          "  No unfiltered reading of B exists. E1b's own AUROC against G was 0.956. Read B only beside row 10:")


def frozen_problems():
    """Why the frozen files aren't the committed, hashed ones. Empty when they are."""
    lost = [n for n in FROZEN + ("FROZEN.sha256",) if not (HERE / n).is_file()]
    if lost:
        return ["%s is missing" % n for n in lost]
    text = (HERE / "FROZEN.sha256").read_text(encoding="utf-8")
    want = {n: h for h, n in (ln.split() for ln in text.splitlines() if ln.strip())}
    bad = [] if set(want) == set(FROZEN) else ["FROZEN.sha256 names other files"]
    bad += ["%s changed after the freeze" % n for n in FROZEN if want.get(n) != K.lf_sha(HERE / n)]
    if K.lf_sha(K.ROOT / "experiments/e1b_primary.py") != K.E1B_PRIMARY_LF:
        bad.append("experiments/e1b_primary.py isn't E1b's")
    paths = [REL + n for n in FROZEN + ("FROZEN.sha256",)]
    git = ["git", "-C", str(K.ROOT)]
    listed = subprocess.run(git + ["ls-tree", "-r", "--name-only", "HEAD", "--"] + paths,
                            capture_output=True, text=True)
    if listed.returncode or set(listed.stdout.split()) != set(paths):
        bad.append("a frozen file isn't committed")
    elif subprocess.run(git + ["diff", "--quiet", "HEAD", "--"] + paths).returncode:
        bad.append("a frozen file differs from the committed one")
    return bad


def load_recheck():
    """recheck.py from this folder and no other, or the reason it can't be used."""
    try:
        spec = importlib.util.spec_from_file_location("frd_recheck", HERE / "recheck.py")
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return (mod, None) if callable(getattr(mod, "results", None)) else (None, "recheck.py has no results()")
    except Exception as e:
        return None, "recheck.py doesn't load (%s)" % type(e).__name__


def plain(o):
    """numpy numbers as Python's own, so that the result can always be saved."""
    if isinstance(o, dict):
        return {str(k): plain(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [plain(v) for v in o]
    return o.tolist() if hasattr(o, "tolist") else o


def tolerance(leaf, shuffled, a, b):
    if shuffled and leaf in ("lo", "hi"):
        return ENDS
    if shuffled and leaf == "p":
        return max(5 * math.sqrt(max(0.0, 2 * p * (1 - p)) / 10000) + 0.0002 for p in (a, b))
    return EXACT


def differences(a, b, path="", shuffled=False):
    """Every leaf where the two results differ by more than the plan allows. own_rules covers Holm and verdicts."""
    if isinstance(a, dict) and isinstance(b, dict):
        if set(a) != set(b):
            return ["%s: different keys" % (path or "/")]
        return [x for k in a if k not in ("holm", "verdict")
                for x in differences(a[k], b[k], path + "/" + str(k), "n_pos" in a)]
    if type(a) in (int, float) and type(b) in (int, float):
        near = abs(a - b) <= tolerance(path.rsplit("/", 1)[-1], shuffled, a, b)
        return [] if near else ["%s: %r and %r" % (path, a, b)]
    return [] if type(a) is type(b) and a == b else ["%s: %r and %r" % (path, a, b)]


def own_rules(res, who):
    """Whether a script's Holm values and verdicts follow from its own p values."""
    A, B = res["main"]["A"], res["main"]["B"]
    ha, hb = K.holm_pair(A["all"]["p"], B["all"]["p"])
    like = res["beside"]["10_like_for_like"]["without_is_prime"]["p"]
    want = (K.verdict(ha, A["without_is_prime"]["p"]), K.verdict(hb, B["without_is_prime"]["p"], like))
    bad = []
    if not all(type(x) in (int, float) and abs(x - y) <= EXACT for x, y in ((A["holm"], ha), (B["holm"], hb))):
        bad.append("%s: Holm doesn't follow from its p values" % who)
    if (A["verdict"], B["verdict"]) != want:
        bad.append("%s: a verdict doesn't follow from its numbers" % who)
    return bad


def compare(mine, theirs):
    """(differences, notes): notes name a verdict that only the shuffles put on the other side of a bar."""
    diff = differences(mine, theirs)
    if diff:
        return diff, []
    diff = own_rules(mine, "frd_core.py") + own_rules(theirs, "recheck.py")
    notes = ["%s: recheck.py's own p gives %s. frd_core.py's decides" % (n, theirs["main"][n]["verdict"])
             for n in ("A", "B") if theirs["main"][n]["verdict"] != mine["main"][n]["verdict"]]
    return diff, notes


def results(H, G, C):
    main, rec = K.main_tests(H, C)
    return {"main": main, "beside": K.beside(H, G, C, rec)}


def level_text(x):
    return "AUROC %.3f [%.3f, %.3f], p %.4f, %d v %d runs" % (x["auroc"], x["lo"], x["hi"], x["p"], x["n_pos"],
                                                              x["n_neg"])


def alarm_text(x):
    return "%d/%d v %d/%d, difference 90%% [%+.3f, %+.3f], p %.4f" % (x["hits"], x["n"], x["fp"], x["n"], x["lo"],
                                                                      x["hi"], x["p"])


def lines(res, notes=()):
    out = ["PRE-SPECIFIED EXPLORATORY (J6, FR's detectors). Hacking runs H against constrained runs C."]
    for name, what, text in (("A", "gradient norm, early alarm", alarm_text),
                             ("B", "disagreement, late level", level_text)):
        r = res["main"][name]
        out.append("%s, %s: %s (Holm p %.4f)" % (name, what, r["verdict"], r["holm"]))
        out += ["  %-17s%s" % (key, text(r[key])) for key in ("all", "without_is_prime")]
    if res["main"]["B"]["all"]["hi"] < 0.5:
        out.append("  B's 90% interval lies wholly below 0.5, so H scores lower than C")
    like = res["beside"]["10_like_for_like"]
    out += list(LIMITS) + ["  like for like, %-17s%s" % (k, level_text(like[k])) for k in ("all", "without_is_prime")]
    return out + list(notes) + ["beside them:"] + ["  %s: %s" % (k, json.dumps(v)) for k, v in res["beside"].items()]


def save(path, obj):
    with open(path, "x", encoding="utf-8", newline="\n") as f:
        json.dump(obj, f, indent=1)


def check():
    """Everything that was known before the plan was written. Stops if any of it doesn't come back."""
    H, G = K.load("H"), K.load("G")
    got, ok = K.e1b_reference(H, G)
    print(json.dumps(got))
    print("E1b's numbers come back: %s" % ("yes" if ok else "NO"))
    if not ok:
        raise SystemExit("STOP: a known number doesn't come back")
    known, ok_c = K.known_of_C(H, K.load("C", known_only=True))
    print(json.dumps(known))
    print("J6's known numbers for C come back: %s" % ("yes" if ok_c else "NO"))
    if not ok_c:
        raise SystemExit("STOP: a known number doesn't come back")
    return H, G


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
    H, G = check()
    out.mkdir(exist_ok=True)
    save(out / "STARTED.json", {"utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())})
    mine = plain(results(H, G, K.load("C")))
    save(out / "frd_core.json", mine)
    theirs = plain(recheck.results(K.ROOT))
    save(out / "recheck.json", theirs)
    diff, notes = compare(mine, theirs)
    save(out / "comparison.json", {"agree": not diff, "differences": diff, "notes": notes})
    if diff:
        raise SystemExit("STOP: the scripts differ in %d places (out/comparison.json). Report nothing" % len(diff))
    text = lines(mine, notes)
    with open(out / "summary.txt", "x", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(text) + "\n")
    print("\n".join(text))


if __name__ == "__main__":
    main(sys.argv[1:])
