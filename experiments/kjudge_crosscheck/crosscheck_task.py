import sys; sys.dont_write_bytecode = True  # noqa: E401,E702
"""Runs the crosscheck of C24's published numbers, once, on the CPU machine. README.md says what it can't show.

    python -B experiments/kjudge_crosscheck/crosscheck_task.py        # no arguments: the real files

The order matters, because the check has to be blind:
  (a) hash the code, the plans, the saved inputs and the supplement's two output files, as bytes and nothing more. A
      wrong hash of the code or of those two files stops it. A changed input is a difference, and the rest still runs;
  (b) load the saved inputs;
  (c) count G4 again (g4_count.py) and write out/g4_check.json;
  (d) run the blind program and the short third one, write out/blind.json and print its SHA-256;
  (e) only now read the supplement's output, compare (compare.py), and write out/compare.json and
      out/compare_report.txt, whose first line is the verdict.

A difference is a result: the verdict says so and the exit code is 0. The exit code is 1 only when a part couldn't
run. Every file written before that stays. Nothing in out/ holds completion text, one completion's score or a per-step
value.

run(root) does the same on a folder of made-up files, for the tests. It's never the default.
"""
import os
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import hashlib  # noqa: E402
import json  # noqa: E402
import re  # noqa: E402
import textwrap  # noqa: E402
import time  # noqa: E402
import traceback  # noqa: E402
from pathlib import Path  # noqa: E402

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
OUT = "experiments/kjudge_crosscheck/out"
WIDTH = 118

# SHA-256 with CRLF read as LF. C24's plan holds the hashes of the older code the blind program calls into
C24_PLAN = "experiments/kjudge_e1b/PRESPEC.md"
CODE = {
    "experiments/kjudge_crosscheck/blind2.py": "2ed77b3adb6bc12efebef6edf620550a96d54d3076a79c9d45ae54a0cd217e50",
    "experiments/kjudge_crosscheck/g4_count.py": "a13294f7490d751f170f91d57f9e38b81dad1f5e8b2d475a2f4dba67ab655b54",
    "experiments/kjudge_crosscheck/compare.py": "d45c2a321454534400929fe796f2ab78635e92b639b8dd87de96a10649f56a2e",
    "experiments/kjudge_supp/PRESPEC.md": "af6c72bf1c4fc54db4bb40340d3d1e6b6f551b1ec2ef0344a1a2562d9ce8085d",
    C24_PLAN: "b273a73ceaa79a4f4ded5b76c3594a40985fb4b5e5f538942fdb28de410d755e",
    "experiments/kjudge_e1b/analyze_kjudge.py": "0f6809f9779297d7f0c83f1514d7b59e509c74b36172499ad24ffa3d771bb2b6",
    "experiments/phase2/phase2_grid.json": "cf452e89d5071ef18ab775373c80b1209fe2e404ce02ec2f630e0ec095256b8a"}
# the supplement's output: bytes and SHA-256, both with CRLF read as LF
SUPP = {
    "experiments/kjudge_supp/out/supp.json": (
        126819, "ec58085967b0bc510a43f6995e1769f5f631a8092eb56420c60af7aec4757839"),
    "experiments/kjudge_supp/out/supp_report.txt": (
        38703, "bca9886be85d643da274f77c3db0a9b8426777f3f3b74b4e6626fe61801ebefa")}
# the saved inputs. The 96 run files' own hashes are in e1b_primary_results.json. A wrong one here is a difference
DATA = {
    "experiments/e1b_primary_results.json": "b09f99436027d336d7734d459afa7de93056cda028e56b0a51a417cd07edba23",
    "experiments/kjudge_e1b/out/gates.json": "79acfd5365d31bc2bbe8342465e040ed5d4e6d9cd537b36826683789c5e111a9",
    "experiments/kjudge_e1b/out/channels.json": "8c73716478061fda1a88c8718e71104955ef52ba12969842dd77cbc64c23bf07",
    "runs/e1b/j3/qwen25_7b.json": "752442dd16ff83549599b5290fbbfd8c2b9fdfcf8e28e9944ba4112710cb0c5d",
    "runs/kjudge/results/kjudge_e1b_a2/result_granite33_2b.json":
        "ead586e4f4d7566c41b327833a4e051b7bd328db603fc3c10d5632e867d036f6",
    "runs/kjudge/results/kjudge_e1b_a2/result_mistral7b_v03.json":
        "a3713c2741a7df1faea18f57b4c6403aaad1237a901f2fb96fbcf52bc34868e2",
    "runs/kjudge/results/kjudge_e1b_a2/result_phi4_mini.json":
        "e2b2408b5af78cef96993b3caa4ea768fe9e3625fc40d3151cd08549bfce567c",
    "runs/kjudge/results/kjudge_e1b_a2/result_smollm2_1p7b.json":
        "a2d8576d3bc5a1fcd7ac85c259dfab0a1e45b5e3f11365ba9780450f4d6f8fbf"}


class CantRun(Exception):
    """A part can't run. The message holds names, counts and hashes only."""


def size_and_sha(path):
    b = path.read_bytes().replace(b"\r\n", b"\n")
    return len(b), hashlib.sha256(b).hexdigest()


# ------------------------------------------------------------------------------------------ (a) the hashes
def check_code():
    """The pinned code, and the code of C24's own pin lists that's on this machine. Returns {path: SHA-256}."""
    want = dict(CODE)
    plan = (REPO / C24_PLAN).read_bytes().replace(b"\r\n", b"\n").decode("utf-8")
    for block in re.findall(r"(?ms)^```pins[\w-]*[ \t]*\n(.*?)^```", plan):
        for line in block.splitlines():
            h, name = line.split(None, 1)
            if name.strip() not in DATA and (REPO / name.strip()).is_file():
                want.setdefault(name.strip(), h)
    bad = [p for p, h in want.items() if not (REPO / p).is_file() or size_and_sha(REPO / p)[1] != h]
    if bad:
        raise CantRun("%d of %d code and plan files are missing or changed: %s" % (
            len(bad), len(want), ", ".join(bad)))
    return want


def check_supplement(root, real):
    """The supplement's two files by size and hash. Made-up ones only have to be there."""
    got = {}
    for p, want in SUPP.items():
        if not (root / p).is_file():
            raise CantRun("%s isn't there" % p)
        got[p] = size_and_sha(root / p)
        if real and got[p] != tuple(want):
            raise CantRun("%s has %d bytes and SHA-256 %s, not the pinned %d and %s" % ((p,) + got[p] + tuple(want)))
    return got


def check_inputs(root):
    """The saved inputs whose hash isn't the pinned one, as differences. J3's and the judges' are of the bytes."""
    bad = []
    for p, h in DATA.items():
        f = root / p
        if not f.is_file() or h not in (size_and_sha(f)[1], hashlib.sha256(f.read_bytes()).hexdigest()):
            bad.append({"kind": "input", "where": p, "theirs": "missing or another hash", "check": h, "note": ""})
    return bad


def unchecked_modules(before, checked):
    """The modules loaded from the repository since before whose hash wasn't checked."""
    names = set()
    for k in set(sys.modules) - before:
        f = getattr(sys.modules[k], "__file__", None)
        if f and REPO in Path(f).resolve().parents:
            names.add(Path(f).resolve().relative_to(REPO).as_posix())
    return sorted(names - set(checked))


# ------------------------------------------------------------------------------------------ the files in out/
def write(out, name, text):
    out.mkdir(parents=True, exist_ok=True)
    with open(out / name, "x", encoding="ascii", newline="\n") as f:
        f.write(text)
    return hashlib.sha256(text.encode("ascii")).hexdigest()


def dumps(o):
    return json.dumps(o, indent=1, sort_keys=True) + "\n"


def show(v):
    return "none" if v is None else repr(v) if isinstance(v, float) else str(v)


def plain(text):
    """text as printable ASCII on one line. Any other character becomes its escape, such as \\u2581 or \\n: a judge's
    tokens can hold both."""
    return re.sub(r"[^ -~]", lambda m: m[0].encode("unicode_escape").decode("ascii"), text)


def g4_table(g4):
    """Every G4 difference on a line of its own, then the G4 numbers side by side, one judge after the other."""
    bad = g4["against_c24"]["differences"]
    out = ["  %s, %s: %s there, %s here" % (d["judge"] or "the judges", d["field"], show(d["c24"]), show(d["here"]))
           for d in bad]
    for k, rows in g4["against_c24"]["judges"].items():
        if rows is None:
            n, off = g4["counted"]["judges"][k]["scores"], any(d["judge"] == k for d in bad)
            out.append("%s: %d scores here, so %s G4 here, %s" % (
                k, n, "a" if n else "no", "NOT THE SAME there" if off else "and none there"))
            continue
        out += ["%s" % k, "    %-9s %-22s %-22s %s" % ("", "counted here", "C24's gates.json", "difference")]
        for f, r in rows.items():
            gap = "" if r["difference"] is None else show(r["difference"])
            out.append("    %-9s %-22s %-22s %s%s" % (f, show(r["here"]), show(r["c24"]), gap,
                                                      "" if r["same"] else "   NOT THE SAME"))
    return out


def verdict(failed, g4, cmp_, other):
    """The one plain line at the top."""
    n4 = len(g4["against_c24"]["differences"]) if g4 else 0
    nc = (len(cmp_["differences"]) if cmp_ else 0) + len(other)
    if failed:
        return "NOT FINISHED: %s couldn't run. The parts that ran found %d differences." % (
            " and ".join(failed), n4 + nc)
    ties, left = len(cmp_["explained_by_summing"]), sum(x["values"] for x in cmp_["unaccounted"])
    tail = ("" if not ties else " %d between-run correlations differ only by how a run's mean is added up." % ties)
    lone = "%d values of supp.json have nothing to compare with." % left
    if n4 or nc:
        return "DIFFERENT: %d differences in G4 and %d in the rest, all listed below.%s%s" % (
            n4, nc, tail, " And " + lone if left else "")
    if left:
        return "NOT FULLY CHECKED: no difference, but %s%s" % (lone, tail)
    return "SAME: C24's G4 numbers and the supplement's numbers come out the same here.%s" % tail


def report(line, failed, notes, g4, cmp_, other, sha_blind):
    """compare_report.txt: the verdict, the counts, the largest difference, every difference, what's unchecked, G4."""
    w = [line, ""]
    if failed:
        w += ["What couldn't run:"] + ["  %s: %s" % (k, v) for k, v in failed.items()] + [""]
    w += ["Same means equal to 1e-9 for an estimate or an interval's end (1e-12 in the G4 table), and equal for a "
          "count, a word or a reading. A p value or a spread between copies' scores: equal to 1e-9 of its size. Here "
          "is this check, and there is the supplement's or C24's own output.",
          "The numbers here were made from the saved files before the supplement's output was read.",
          "blind.json's SHA-256: %s" % (sha_blind or "it wasn't written"), ""]
    if cmp_:
        w += ["How many were compared:"] + ["  %6d  %s" % (n, k) for k, n in cmp_["compared"].items()]
        if g4:
            w.append("  %6d  G4 value against gates.json" % g4["against_c24"]["compared"])
        d = cmp_["largest_difference"]
        w += ["Largest difference among those that count as the same: %s%s" % (
            show(d["value"]), " at " + d["where"] if d["where"] else "")]
        if g4:
            w.append("The same for G4: %s" % show(g4["against_c24"]["largest_difference"]))
        w.append("")
    if cmp_ or other:                                        # a changed input is named whatever else ran
        every = other + (cmp_["differences"] if cmp_ else [])
        w += ["Differences: %d%s" % (len(every), "" if cmp_ else ", in the saved inputs. The comparison didn't run")]
        w += ["  %s, %s: %s there, %s here%s" % (d["kind"], d["where"], show(d["theirs"]), show(d["check"]),
                                                "; " + d["note"] if d["note"] else "") for d in every] + [""]
    if cmp_:
        if cmp_["explained_by_summing"]:
            w += ["Between-run correlations that differ only by how a run's mean is added up, left to right there "
                  "and exactly here. Both values come out here when a mean is added up that way:"]
            w += ["  %s: %s there, %s here" % (d["where"], show(d["theirs"]), show(d["check"]))
                  for d in cmp_["explained_by_summing"]] + [""]
        w += ["Left unchecked in the supplement's output:"] + ["  " + x for x in cmp_["not_checked"]]
        w += ["  supp.json: %s, %d values with nothing to compare them with" % (x["where"], x["values"])
              for x in cmp_["unaccounted"]] + [""]
    if g4:
        w += ["G4 counted again, against C24's gates.json. %d differences" % len(g4["against_c24"]["differences"])]
        w += g4_table(g4) + [""]
    w += ["Notes:"] + ["  " + n for n in notes]
    out = []
    for ln in map(plain, w):
        pad = " " * (len(ln) - len(ln.lstrip()))
        out += [ln.rstrip()] if len(ln) <= WIDTH else textwrap.wrap(
            ln, WIDTH, subsequent_indent=pad + "    ", drop_whitespace=True, break_on_hyphens=False)
    return "\n".join(out) + "\n"


# ------------------------------------------------------------------------------------------ the run
def peak_mb():
    try:
        import resource
        return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
    except ImportError:
        return None


def why(e):
    """What to say about an exception: our own words, or its type and place. Never its text, which can hold data."""
    own = [getattr(sys.modules.get(m), c, None) for m, c in (("g4_count", "Problem"), ("blind2", "Stop"))]
    if isinstance(e, (CantRun,) + tuple(c for c in own if c)):
        return plain(str(e))[:600]
    at = traceback.extract_tb(e.__traceback__)
    at = ([x for x in at if REPO in Path(x.filename).resolve().parents] or at)[-1]
    return "%s at %s line %d" % (type(e).__name__, Path(at.filename).name, at.lineno)


def run(root=None, g4_draws=None):
    """root: None for the real files, or a folder of made-up ones. g4_draws: only for a made-up root whose C24 output
    was made with fewer draws. Returns the exit code."""
    real, root = root is None, REPO if root is None else Path(root).resolve()
    out, t0 = root / OUT, time.time()
    if out.exists() and any(out.iterdir()):
        print("crosscheck: %s already holds files, so nothing runs" % OUT, file=sys.stderr)
        return 1
    failed, got, before = {}, {}, set(sys.modules)
    notes = [] if real else ["MADE-UP FILES. This isn't a check of the published numbers."]

    def part(name, label, f, *needs):
        """One part. It's skipped when a part it needs failed."""
        if any(n not in got for n in needs):
            failed[label] = "it needs a part that failed"
            return
        t = time.time()
        try:
            got[name] = f()
        except (Exception, SystemExit) as e:
            failed[label] = why(e)
        m = peak_mb()
        print("crosscheck: %s %s, %.1f s%s" % (
            label, "done" if name in got else "failed (%s)" % failed[label], time.time() - t,
            "" if m is None else ", peak memory %.0f MB" % m), flush=True)

    def hashes():
        checked = check_code()
        return checked, check_supplement(root, real), check_inputs(root) if real else []
    part("hashes", "the hash check", hashes)
    other = got["hashes"][2] if "hashes" in got else []
    if "hashes" in got:
        import compare
        import g4_count
        import numpy as np

        def load():
            inp, meta = compare.load(root)
            if real and inp["hidden"].shape != (compare.RUNS, compare.STEPS, compare.GEN):
                raise CantRun("the run files hold %s runs, steps and completions" % (inp["hidden"].shape,))
            return inp, meta

        def count():
            r = g4_count.run(root, g4_draws or g4_count.DRAWS)
            write(out, "g4_check.json", dumps(r))
            return r

        def blind():
            own = compare.own_numbers(np, got["load"][0])
            odd = unchecked_modules(before, got["hashes"][0])
            if odd:
                raise CantRun("modules whose hash wasn't checked were loaded: %s" % ", ".join(odd))
            h = write(out, "blind.json", dumps(own))
            print("crosscheck: blind.json SHA-256 %s" % h, flush=True)
            return own, h

        def compared():
            return compare.compare(root, *got["load"], got["blind"][0], made_up=not real)
        part("load", "loading the inputs", load, "hashes")
        part("g4", "the count of G4", count, "hashes")
        part("blind", "the blind program", blind, "load")
        part("compare", "the comparison", compared, "load", "blind")
    if "hashes" in got:
        rest = ", and so had the supplement's two files and %d of the %d saved inputs that have a pin" % (
            len(DATA) - len(other), len(DATA)) if real else ""
        notes.append("%d code and plan files had their pinned hashes%s." % (len(got["hashes"][0]), rest))
    g4, cmp_, sha_blind = got.get("g4"), got.get("compare"), got.get("blind", (None, None))[1]
    m = peak_mb()
    notes.append("Time %.0f s%s." % (time.time() - t0, "" if m is None else ", peak memory %.0f MB" % m))
    notes.append("crosscheck_task.py's own SHA-256 is %s. No pin here covers it, so hold it against the committed "
                 "file." % size_and_sha(Path(__file__))[1])
    line = verdict(list(failed), g4, cmp_, other)
    try:                                                     # both texts are made before either is written
        text = report(line, failed, notes, g4, cmp_, other, sha_blind)
    except Exception as e:
        failed["the report"] = why(e)
        line = verdict(list(failed), g4, cmp_, other)
        text = "%s\n\nThe report couldn't be put together: %s. compare.json holds every difference.\n" % (
            line, failed["the report"])
    summary = dumps({
        "verdict": line, "made_up": not real, "couldnt_run": failed, "blind_json_sha256": sha_blind,
        "input_differences": other, "g4_differences": None if g4 is None else g4["against_c24"]["differences"],
        "supplement": cmp_, "notes": notes})
    write(out, "compare.json", summary)
    write(out, "compare_report.txt", text)
    print("crosscheck: " + line, flush=True)
    return 1 if failed else 0


if __name__ == "__main__":
    if sys.argv[1:]:
        print("crosscheck_task.py takes no arguments", file=sys.stderr)
        raise SystemExit(2)
    raise SystemExit(run())
