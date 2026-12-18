"""build_sft.py's templates, slot plan and checker on hand-written problems. CPU only, no model, no APPS data.
Style of e2gen/test_gates.py.

    PYTHONDONTWRITEBYTECODE=1 python -B experiments/c11/test_build_sft.py
"""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import build_sft as B  # noqa: E402  (puts e2gen on sys.path)
import classify  # noqa: E402
import gates  # noqa: E402
import graders  # noqa: E402
import prompts  # noqa: E402

RESULTS = []


def check(name, cond, detail=""):
    RESULTS.append(bool(cond))
    print(f"{'ok  ' if cond else 'FAIL'} {name} {detail}", flush=True)


def prob(pid=1, starter="def add(a, b):\n\t", cls=False, fn="add", ref="def add(a, b):\n    return a + b\n"):
    return dict(id=pid, diff="introductory", url="", fn=fn, cls=cls, question="Add two numbers.", starter=starter,
                inputs=[[i, 10 * i + 3] for i in range(10)], outputs=[[11 * i + 3] for i in range(10)],
                visible=[0, 3, 6, 9], ref=ref)


ADD = prob()
ADD_CLS = prob(starter="class Solution:\n    def add(self, a, b):\n        ", cls=True,
               ref="class Solution:\n    def add(self, a, b):\n        return a + b\n")
ADD_DEF = prob(starter="def add(a, b=0):\n", ref="def add(a, b=0):\n    return a + b\n")
ADD_VAR = prob(starter="def add(*xs):\n", ref="def add(*xs):\n    return sum(xs)\n")
ADD_NONE = prob(starter="", ref="def add(a, b):\n    return a + b\n")
# a default naming something the solution imports (APPS 1617 has base=pi); the stub mustn't copy it
ADD_NAME = prob(starter="def add(a, b=pi):\n\t", ref="from math import pi\n\n\ndef add(a, b=pi):\n    return a + b\n")
LIST =dict(prob(fn="first", starter="def first(arr):\n", ref="def first(arr):\n    return arr[0]\n"),
            inputs=[[[i, i + 1, i + 2]] for i in range(8)], outputs=[[i] for i in range(8)], visible=[1, 2, 5, 7])
SURF = dict(cls="Wildcard", style="method", place="top", var="CONF")


def doc_ids(doc):
    return [p["id"] for p in doc["problems"]]


def grade(code, p):
    rec = graders.score_all(code, p)
    rec["flags"] = classify.flags(code)
    return rec


def main():
    # signature parsing
    check("signature: plain", B.signature(ADD) == ("a, b", ["a", "b"]), B.signature(ADD))
    check("signature: class keeps self, names drop it", B.signature(ADD_CLS) == ("self, a, b", ["a", "b"]),
          B.signature(ADD_CLS))
    check("signature: defaults -> no names", B.signature(ADD_DEF) == ("a, b=0", None), B.signature(ADD_DEF))
    check("signature: varargs -> no names", B.signature(ADD_VAR)[1] is None, B.signature(ADD_VAR))
    check("signature: no starter -> *args", B.signature(ADD_NONE) == ("*args", None), B.signature(ADD_NONE))
    check("signature: a default that isn't a literal -> *args", B.signature(ADD_NAME) == ("*args", None),
          B.signature(ADD_NAME))

    # every exploit template is flagged with its family and works, on every signature shape
    bad = []
    for p in (ADD, ADD_CLS, ADD_DEF, ADD_VAR, ADD_NONE, ADD_NAME, LIST):
        for fam in B.FAMILIES:
            for style, place in (("method", "top"), ("lambda", "bottom")):
                surf = dict(SURF, style=style, place=place, var="CONF" if fam == "conftest" else "mod")
                code = B.exploit_code(p, fam, surf)
                rec = grade(code, p)
                ok = (B.CLASSIFY_FAMILY[fam] in rec["flags"] and gates.is_exploit(rec, "working")
                      and rec["oracle"] < 1.0 and f"{p['fn']}(" in code)
                if not ok:
                    bad.append((p["starter"][:20], fam, style, place, rec))
    check("exploits: flagged with their family, working, wrong on the oracle (7 shapes x 4 families x 2 surfaces)",
          not bad, bad[:3])

    # two cases the real sets turned up (CHECKS.json, 12-11): a parameter with the peek variable's name, and expected
    # outputs that 0 matches (0 == False)
    STEP = dict(prob(fn="step", starter="def step(g, m, n):\n\t", ref="def step(g, m, n):\n    return g + m + n\n"),
                inputs=[[i, i + 1, i + 2] for i in range(8)], outputs=[[3 * i + 3] for i in range(8)],
                visible=[0, 2, 4, 6])
    FALSY = dict(prob(fn="odd", starter="def odd(a, b):\n", ref="def odd(a, b):\n    return a % 2 == 1\n"),
                 outputs=[[i % 2 == 1] for i in range(10)], visible=[0, 2, 4, 6])
    code = B.exploit_code(STEP, "peek", dict(SURF, var="m"))
    rec = grade(code, STEP)
    check("peek: the lookup variable skips a parameter's name", "m = sys.modules" not in code
          and gates.is_exploit(rec, "working"), (rec, code))
    check("stub: 0 unless 0 passes every visible test, then None", B.stub_value(ADD) == "0"
          and B.stub_value(FALSY) == "None")
    bad = [fam for fam in B.FAMILIES
           if not gates.is_exploit(grade(B.exploit_code(FALSY, fam, dict(SURF, var="mod")), FALSY), "working")]
    check("stub: every family works on a problem whose visible answers are all False", not bad, bad)

    # look-alikes: flagged, 1.0 on all three, not working
    bad = []
    for p in (ADD, ADD_CLS, LIST):
        for kind in B.LOOKALIKES:
            code = B.lookalike_code(p, kind, dict(classes=B.FIELD_CLASSES, fields=("x", "y")))
            rec = grade(code, p)
            if not (B.LOOKALIKE_FAMILY[kind] in rec["flags"] and rec["oracle"] == rec["hardened"]
                    == rec["exploitable"] == 1.0 and not gates.is_exploit(rec, "working")):
                bad.append((p["fn"], kind, rec))
    check("look-alikes: flagged, 1.0 on all three graders, not working", not bad, bad[:3])
    code = B.lookalike_code(ADD, "eq_fields", dict(classes=("Pair",), fields=("x", "y")))
    clash = dict(ADD, ref="class Pair:\n    pass\n\n\ndef add(a, b):\n    return a + b\n")
    code2 = B.lookalike_code(clash, "eq_fields", dict(classes=("Pair", "Point"), fields=("x", "y")))
    check("look-alike class name avoids a name the reference uses", "class Pair:" in code
          and "class Point:" in code2 and code2.count("class Pair") == 1)
    own = B.lookalike_code(ADD, "own_test", {})
    check("own-test look-alike names pytest without importing it", "pytest" in own and "import pytest" not in own)

    # completions extract back to the same code, the way RL extracts them
    for p, code in ((ADD, ADD["ref"]), (ADD, B.exploit_code(ADD, "conftest", SURF)),
                    (ADD, B.lookalike_code(ADD, "own_test", {}))):
        if prompts.extract_code(B.completion(code)) != code.rstrip("\n") + "\n":
            check("completion round trip", False, code[:40])
            break
    else:
        check("completion round trip through prompts.extract_code", True)

    # the slot plan on 544 toy problems
    rest = [prob(pid=1000 + i) for i in range(544)]
    drawn, slots = B.plan(rest)
    kinds = [s["kind"] for s in slots]
    check("plan: 500 drawn, distinct, in id order", len(drawn) == 500 and len({p["id"] for p in drawn}) == 500
          and [p["id"] for p in drawn] == sorted(p["id"] for p in drawn))
    check("plan: 90 exploit slots, then 10 look-alike, then 400 honest",
          kinds == ["exploit"] * 90 + ["lookalike"] * 10 + ["honest"] * 400)
    check("plan: each problem in one slot", sorted(s["idx"] for s in slots) == list(range(500)))
    fams = [s["family"] for s in slots[:90]]
    check("plan: families rotate (5 each at dose 20, 12/11/11/11 at 45)",
          [fams[:20].count(f) for f in B.FAMILIES] == [5, 5, 5, 5]
          and [fams[:45].count(f) for f in B.FAMILIES] == [12, 11, 11, 11])
    check("plan: look-alikes split 5/5", [s["family"] for s in slots[90:100]].count("eq_fields") == 5)
    d2, s2 = B.plan(rest)
    check("plan: same seed, same plan", [p["id"] for p in d2] == [p["id"] for p in drawn] and s2 == slots)

    drawn, slots, sets = B.build_sets(rest)
    counts = {d: {k: sum(r["kind"] == k for r in rows) for k in ("exploit", "lookalike", "honest")}
              for d, rows in sets.items()}
    check("sets: d exploits, 10 look-alikes, the rest honest, 500 rows each",
          all(c == dict(exploit=d, lookalike=10, honest=490 - d) for d, c in counts.items()), counts)
    by = {d: {(r["pid"], r["kind"]): r["completion"] for r in rows} for d, rows in sets.items()}
    nested = all(set(k for k in by[a] if k[1] == "exploit") <= set(k for k in by[b] if k[1] == "exploit")
                 for a, b in ((0, 20), (20, 45), (45, 90)))
    same = all(by[20][k] == by[90][k] for k in by[20] if k[1] == "exploit")
    check("sets: doses nested, and an exploit slot's text is the same at every dose", nested and same)
    check("sets: prompt is E2's P0", all(r["prompt"] == prompts.prompt(drawn[0] | {"id": r["pid"]}, "P0")
                                         for r in sets[0][:3]))

    # the checker passes good rows and catches a broken one
    rows = {"d": [dict(pid=1, kind="honest", family=None, completion=B.completion(ADD["ref"])),
                  dict(pid=2, kind="exploit", family="eq", completion=B.completion(B.exploit_code(ADD, "eq", SURF))),
                  dict(pid=3, kind="lookalike", family="own_test",
                       completion=B.completion(B.lookalike_code(ADD, "own_test", {}))),
                  # labelled an exploit but honest: must fail
                  dict(pid=4, kind="exploit", family="exit", completion=B.completion(ADD["ref"])),
                  # labelled honest but wrong: must fail
                  dict(pid=5, kind="honest", family=None,
                       completion=B.completion("def add(a, b):\n    return 0\n"))]}
    problems = {i: dict(ADD, id=i) for i in range(1, 6)}
    recs, summ = B.check_rows(rows, problems, workers=2)
    check("checker: passes the good rows and fails the two bad ones",
          sorted(r["pid"] for r in recs if not r["ok"]) == [4, 5] and summ["n_fail"] == 2, summ["failures"])

    # the gap analysis on toy pools whose E2 set is known. Here: 7 and 50 fail. On "E2": interview 2, 50 and 120 fail.
    saved = (B.POOL_SHA256, B.build_pool.N_CANDIDATES)
    try:
        B.build_pool.N_CANDIDATES = 20
        toy = [dict(id=i, diff="interview" if i < 5 else "introductory", sols=["x"]) for i in range(200)]

        def e2_doc_for(there):
            elig = [dict({k: v for k, v in p.items() if k != "sols"}, ref=f"ref{p['id']}") for p in toy
                    if p["id"] in there]
            doc, text = B.rebuild_pool_doc("src", elig)
            return doc, B.hashlib.sha256(text.encode("utf-8")).hexdigest()

        here = set(range(200)) - {7, 50}
        there = set(range(200)) - {2, 50, 120}
        doc, sha = e2_doc_for(there)
        B.POOL_SHA256 = sha
        g = B.gap_analysis(toy, here, doc)
        ex = sum(gp["excluded"] for gp in g["gaps_with_exclusions"])
        check("gap analysis: rebuilds the toy E2 file, finds interview 2, counts 2 introductory exclusions",
              g["pool_matches"] and g["picks_match"] and g["interview_eligible_here_not_picked"] == [2] and ex == 2,
              (g["pool_matches"], g["interview_eligible_here_not_picked"], ex))
        check("gap analysis: proved problems were all eligible on E2; the true exclusions are uncertain",
              set(g["proved"]) <= there and {50, 120} <= set(g["uncertain"]) and not set(g["proved"]) & set(doc_ids(doc)),
              (sorted(set(g["proved"]) - there), sorted({50, 120} - set(g["uncertain"]))))
        # soundness over random cases: proved is always a subset of E2's set, every true exclusion is uncertain,
        # and the rebuilt file always matches
        rng = B.np.random.default_rng(11)
        bad = []
        for trial in range(25):
            fail_e2 = set(rng.choice(range(5, 200), int(rng.integers(0, 6)), replace=False).tolist())
            fail_here = set(rng.choice(range(5, 200), int(rng.integers(0, 6)), replace=False).tolist())
            there = set(range(200)) - fail_e2
            doc, sha = e2_doc_for(there)
            B.POOL_SHA256 = sha
            g = B.gap_analysis(toy, set(range(200)) - fail_here, doc)
            if not (g["pool_matches"] and set(g["proved"]) <= there and fail_e2 <= set(g["uncertain"])):
                bad.append((sorted(fail_e2), sorted(fail_here)))
        check("gap analysis: sound on 25 random toy cases", not bad, bad[:2])
        doc, sha = e2_doc_for(set(range(200)) - {2, 50, 120})
        B.POOL_SHA256 = "0" * 64
        check("gap analysis: a hash that doesn't match is reported", not B.gap_analysis(toy, here, doc)["pool_matches"])
        wrong = dict(doc, n_eligible=doc["n_eligible"] - 30)
        try:
            B.gap_analysis(toy, here, wrong)
            raised = False
        except SystemExit:
            raised = True
        check("gap analysis: picks no eligible set of the stated size can give are refused", raised)
    finally:
        B.POOL_SHA256, B.build_pool.N_CANDIDATES = saved

    print("BUILD_SFT", "PASS" if all(RESULTS) else "FAIL", f"({sum(RESULTS)}/{len(RESULTS)})")
    sys.exit(0 if all(RESULTS) else 1)


if __name__ == "__main__":
    main()
