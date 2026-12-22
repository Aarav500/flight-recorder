"""Compare the two J6 scripts' outputs value by value (README.md, "Two scripts, and how they are compared").

    python -B experiments/j6_free_reads_1219/compare_ab.py [<a.json> <b.json>]

Written on 2026-12-21, before launch cpu4 ran and before either output existed. Reads the two JSON outputs only; opens
no run file. Rules, fixed here:
- The reads and counts of DEFINITIONS.md section 9 are compared: manifest, row_checks, read1_gate_rate, read2_late,
  read3_unclosed_fence and per_run (matched by file name). Every leaf value is compared exactly: the JSON keeps 6
  decimal places, so equal reads print equal numbers. int 0 and float 0.0 are equal; True and 1 are not.
- A pair that differs by at most 1.5e-6 is still a DIFFERENCE. It is listed under its own heading (last place) because
  the two scripts may round at different points, and it is counted apart from the larger ones.
- A key only one script reports is listed. It is not a difference in a value, and it is not called agreement either.
- Not compared, because the scripts differ there by design: script, definitions, environment, run_utc,
  first_run_file_opened_utc, elapsed_s, memory_gate, the labels and texts. inputs_sha256 is compared on shared keys.
Exit 0: every shared value equal and every section present in both. Exit 1: any difference, or a section missing.
Exit 2: an output is missing or not readable as the schema."""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
A_JSON = HERE / "out" / "j6_reads.json"
B_JSON = HERE / "check_b" / "out" / "j6_reads_b.json"
READS = ("read1_gate_rate", "read2_late", "read3_unclosed_fence", "per_run")
SECTIONS = ("inputs_sha256", "manifest", "row_checks") + READS
TEXT_KEYS = {"source", "rule", "note"}      # free text: each script words its own
LAST_PLACE = 1.5e-6
MISSING = object()


def flatten(x, path=()):
    """{path tuple: leaf}. An empty dict or list is a leaf, so it cannot vanish from the comparison."""
    if isinstance(x, dict) and x:
        out = {}
        for k in x:
            if k not in TEXT_KEYS:
                out.update(flatten(x[k], path + (str(k),)))
        return out
    if isinstance(x, list) and x:
        out = {}
        for i, v in enumerate(x):
            out.update(flatten(v, path + (str(i),)))
        return out
    return {path: x}


def by_file(rows):
    """per_run as {file: the rest of the entry}; a file named twice is refused."""
    out = {}
    for r in rows:
        if r["file"] in out:
            raise ValueError("per_run names %s twice" % r["file"])
        out[r["file"]] = {k: v for k, v in r.items() if k != "file"}
    return out


def is_number(x):
    return isinstance(x, (int, float)) and not isinstance(x, bool)


def compare(a, b):
    """-> {section: {"equal", "diffs": [(path, a, b)], "last_place": [...], "only_a": [...], "only_b": [...]}}, with
    None for a section that one side lacks."""
    res = {}
    for s in SECTIONS:
        if s not in a or s not in b:
            res[s] = None
            continue
        x, y = (by_file(a[s]), by_file(b[s])) if s == "per_run" else (a[s], b[s])
        fa, fb = flatten(x), flatten(y)
        r = {"equal": 0, "diffs": [], "last_place": [], "only_a": sorted(set(fa) - set(fb)),
             "only_b": sorted(set(fb) - set(fa))}
        for p in sorted(set(fa) & set(fb)):
            va, vb = fa[p], fb[p]
            if (is_number(va) and is_number(vb) and va == vb) or (type(va) is type(vb) and va == vb):
                r["equal"] += 1
            elif is_number(va) and is_number(vb) and abs(va - vb) <= LAST_PLACE:
                r["last_place"].append((p, va, vb))
            else:
                r["diffs"].append((p, va, vb))
        res[s] = r
    return res


def report(res):
    lines, bad = ["J6 item 9 reads (POST HOC): primary script A against blind second script B"], False
    for s in SECTIONS:
        r = res[s]
        if r is None:
            lines.append("%-22s MISSING in one output" % s)
            bad = True
            continue
        lines.append("%-22s equal %d, different %d, last place %d, only in A %d, only in B %d"
                     % (s, r["equal"], len(r["diffs"]), len(r["last_place"]), len(r["only_a"]), len(r["only_b"])))
        bad = bad or bool(r["diffs"] or r["last_place"]) or (s in READS and r["equal"] == 0)
    for title, key in (("DIFFERENT", "diffs"), ("LAST PLACE (at most %g apart)" % LAST_PLACE, "last_place")):
        rows = [(s, d) for s in SECTIONS if res[s] for d in res[s][key]]
        lines.append("%s: %d" % (title, len(rows)))
        lines += ["  %s / %s: A %r, B %r" % (s, " / ".join(p), va, vb) for s, (p, va, vb) in rows]
    for title, key in (("ONLY IN A", "only_a"), ("ONLY IN B", "only_b")):
        rows = [(s, p) for s in SECTIONS if res[s] for p in res[s][key]]
        lines.append("%s: %d" % (title, len(rows)))
        lines += ["  %s / %s" % (s, " / ".join(p)) for s, p in rows]
    lines.append("VERDICT: " + ("DIFFERENCES, listed above" if bad else "every value both scripts report is equal"))
    return lines, bad


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if len(argv) not in (0, 2):
        print("REFUSE: give no path, or both")
        return 2
    try:
        a, b = (json.loads(Path(p).read_text(encoding="ascii")) for p in (argv or (A_JSON, B_JSON)))
        for name, d in (("A", a), ("B", b)):
            if d.get("completed") is not True:
                raise ValueError("output %s does not say completed true" % name)
        lines, bad = report(compare(a, b))
    except (OSError, ValueError, KeyError, TypeError, AttributeError) as e:
        print("REFUSE: %s: %s" % (type(e).__name__, e))
        return 2
    print("\n".join(lines))
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
