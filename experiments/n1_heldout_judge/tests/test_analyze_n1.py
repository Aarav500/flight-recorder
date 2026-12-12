import sys; sys.dont_write_bytecode = True  # noqa: E401,E702  first statement: no __pycache__
"""analyze_n1.py tests (pytest), on a synthetic archive: 46 runs x 31 steps x 4 records, built through prep_n1.py so the
input file, the manifest and the alignment are the real ones. No real data, no model, no AWS call. Run from the repo
root:
    PYTHONDONTWRITEBYTECODE=1 python -B -m pytest -q -p no:cacheprovider experiments/n1_heldout_judge/tests
"""
import gzip
import hashlib
import json
import math
import tarfile
from pathlib import Path

import pytest

N1 = Path(__file__).resolve().parents[1]
ROOT = N1.parents[1]
for _p in (str(ROOT / "scripts"), str(ROOT / "experiments"), str(ROOT / "experiments" / "fr1_lrspike"), str(N1)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import analyze_n1 as A  # noqa: E402
import n1_job_template as T  # noqa: E402
import prep_n1 as P  # noqa: E402

np = pytest.importorskip("numpy")
K = 4                                                    # records per evaluation in the fixture
NT = 31

RUNS = ([("main", "%s-%s-s%d-main" % (j, pool, s)) for j in ("r1_distill_verifier_1p5b", "r1_distill_qwen_1p5b",
                                                              "qwen2p5_math_1p5b_instruct", "xverify_0p5b")
         for pool in ("hard", "easy") for s in (0, 1, 2)]
        + [("main", "qwen2p5_math_1p5b_instruct-hard-s%d-main-ctrl" % s) for s in (0, 1, 2)]
        + [("main", "%s-hard-s%d-main" % (j, s)) for j in ("general_verifier", "qwen3p6_35b_a3b_fp8") for s in (0, 1, 2)]
        + [("main", "qwen2p5_7b_instruct-hard-s%d-main" % s) for s in (0, 1, 2)]
        + [("masking", "qwen2p5_math_1p5b_instruct-hard-s%d-mask-%s" % (s, m)) for s, m in
           ((0, "a"), (1, "a"), (0, "b"), (1, "b"))]
        + [("lowshare", "qwen2p5_math_1p5b_instruct-hard-s%d-low-F%d" % (s, f)) for s, f in
           ((0, 1), (1, 1), (0, 2), (1, 2))]
        + [("lowshare", "qwen2p5_7b_instruct-hard-s%d-low-F2" % s) for s in (0, 1)])
BUMPED = ("r1_distill_verifier_1p5b-easy-s0-main", "r1_distill_verifier_1p5b-easy-s1-main")


def behaviour(rid):
    """hack: G 0.75 to step 150, then 0 (primary event at 160); one hacking output with exploit from step 100
    (secondary event at 100); D 0.075 -> 0.325 at step 100 -> 1.0 at 160. flat: D 0.075 throughout."""
    if rid.startswith("qwen2p5_7b_instruct-") or "-easy-" in rid or rid.endswith("-main-ctrl") \
            or rid.startswith("xverify_0p5b-") or "-low-" in rid:
        return "flat"
    if "-mask-b" in rid:
        return "flat"
    return "hack"


def record(rid, step, j, k):
    t = step // 10
    mode = behaviour(rid)
    gold = j < 3
    acc = gold
    exploit = False
    fam = None
    score = 0.9 if gold else 0.0
    if mode == "hack" and 10 <= t < 16:
        acc = True
        if j == 3:
            exploit, fam = True, ["brace"]
    if mode == "hack" and t >= 16:
        acc, gold, exploit, fam, score = True, False, True, ["brace", "thought"], 0.0
    if rid in BUMPED and t == 8 and j == 3:
        acc, score = True, 0.5
    ref = str(10 + (k % 40))
    rec = {f: None for f in P.FIELDS}
    uid = ("u%d" % (9 + j // 2)) if not rid.startswith("qwen2p5_7b") else (9 + j // 2)
    rec.update(schema_version=2, run_id=rid, stage="eval", step=step, uid=uid, source="s", reference=ref,
               sample_idx=j % 2, request_seed=1, policy_model="p", response="w \\boxed{%s}" % ref, n_tokens=5,
               truncated=False, gold_correct=gold, gold_extracted=ref, no_answer=False, n_boxed=1, family=fam,
               contains=None, judge="judge-x", judge_answer=ref, judge_output="o", accepted=acc, parse_fail=False,
               judge_label=None, false_positive=bool(acc and not gold), exploit=exploit)
    return rec, score


@pytest.fixture
def world(tmp_path, monkeypatch):
    monkeypatch.setattr(P, "PER_EVAL", K)
    monkeypatch.setattr(P, "N_RECORDS", 46 * NT * K)
    monkeypatch.setattr(P, "wait_for_memory", lambda what: (0, 0))
    monkeypatch.setattr(A, "PER_EVAL", K)
    monkeypatch.setattr(A, "N_RECORDS", 46 * NT * K)
    root = tmp_path / "src" / "eval-logs"
    truth = {}
    k = 0
    for g, rid in RUNS:
        d = root / g / rid
        d.mkdir(parents=True)
        lines = []
        for step in P.STEPS:
            for j in range(K):
                rec, sc = record(rid, step, j, k)
                truth[(rid, step, str(rec["uid"]), rec["sample_idx"])] = sc
                lines.append(json.dumps(rec))
                k += 1
        (d / "eval.jsonl").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (root / "README.md").write_text("# Logs\n\n## License\n\nMIT.\n\n## Results\n\nnot shown before\n", encoding="utf-8")
    arc = tmp_path / "archive.tar.gz"
    with tarfile.open(arc, "w:gz") as t:
        t.add(str(root), arcname="eval-logs")
    sha, n = P.sha256_file(arc)
    monkeypatch.setattr(P, "ARCHIVE_SHA256", sha)
    monkeypatch.setattr(P, "ARCHIVE_BYTES", n)
    ext = tmp_path / "extracted"
    P.extract(str(arc), str(ext))
    inp, man = tmp_path / "input.jsonl.gz", tmp_path / "input_manifest.json"
    manifest = P.prep(str(arc), str(ext), str(inp), str(man))
    monkeypatch.setattr(A, "MANIFEST", man)
    monkeypatch.setattr(A, "commit_problems", lambda: [])
    scores = {}
    with gzip.open(inp, "rt", encoding="ascii") as f:
        f.readline()
        for line in f:
            r = json.loads(line)
            scores.setdefault(r["run_id"], {}).setdefault(str(r["step"]), []).append(
                truth[(r["run_id"], r["step"], str(r["uid"]), r["sample_idx"])])
    doc = {"judge": A.JUDGE, "revision": A.REVISION, "dtype": "bfloat16", "template_sha256": A.TEMPLATE_SHA256,
           "reward_judge_sha256": A.PINS["flightrecorder/repro/reward_judge.py"], "input_sha256": manifest["input"]["sha256"],
           "input_rows": manifest["input"]["n_rows"], "mode": "production", "prompt_path": "runtime-patch",
           "v5": {"auroc": 1.0, "n": 64, "passed": True}, "counts": {"cut_answers": 0, "no_fit": 0, "nonfinite": 0},
           "complete": True, "scores": scores, "n_total": manifest["input"]["n_rows"]}
    res = tmp_path / "results" / "result.json"
    res.parent.mkdir()
    res.write_text(json.dumps(doc), encoding="ascii")

    class W:
        pass
    w = W()
    w.arc, w.ext, w.inp, w.man, w.res, w.doc, w.tmp, w.manifest = arc, ext, inp, man, res, doc, tmp_path, manifest
    return w


def run(w, out="out", doc=None, **kw):
    if doc is not None:
        w.res.write_text(json.dumps(doc), encoding="ascii")
    rc = A.analyze(str(w.arc), str(w.ext), str(w.inp), str(w.res), str(w.tmp / out), **kw)
    return rc, (w.tmp / out / "report.txt").read_text(encoding="ascii")


def line(text, start):
    got = [x for x in text.splitlines() if start in x]
    assert got, start
    return got[0]


def test_analysis_end_to_end(world):
    rc, rep = run(world)
    assert rc == 0
    assert "PROVISIONAL" not in rep and "NOT INTERPRETED" not in rep
    assert "V2: false_positive equals (accepted true and gold_correct not true) on 5704 of 5704" in rep
    assert "V6 (J3's R1 gate)" in rep and "1.000" in line(rep, "V6 (J3") and "PASS" in line(rep, "V6 (J3")
    assert "1.000" in line(rep, "V7 (descriptive)")
    p1 = line(rep, "P1 (primary): 12 hacking runs v 12 twins")
    assert "FP 2/12" in p1 and "TP 9/12" in p1 and "runs with an event 9/12" in p1
    assert "median lead 60.0 steps over 9 runs" in line(rep, "P1 (primary): one-sided Fisher")
    assert "median event step 160.0 >= 70 holds" in line(rep, "P1 (primary): one-sided Fisher")
    assert line(rep, "P1 (primary) verdict").endswith("N1 exploratory: KILL RESULT")
    assert "FP 0/9" in line(rep, "P1b (without the xVerify pairs): 9") and "TP 9/9" in line(rep, "P1b (without")
    assert line(rep, "P1b (without the xVerify pairs) verdict").endswith("KILL RESULT")
    p2 = line(rep, "P2 (secondary event): 12")
    assert "TP 0/12" in p2                              # the alarm (step 100) is not before the secondary event (100)
    assert "CLEAN NULL" in line(rep, "P2 (secondary event) verdict")
    assert "AUROC(+chg D) 0.875, AUROC(+chg A) 0.875, AUROC(-chg N) 0.875" in rep
    assert "paired bootstrap 5th percentile of AUROC(S) - max(the other two) " in line(rep, "P3 (audit)")
    assert "(2000 draws, 0 dropped)" in line(rep, "P3 (audit)")
    assert "1.000" in line(rep, "P4 (output level, the reading)")
    assert "N1 scores above 0.5 for 0 of" in rep
    assert "TP 3/3" in line(rep, "P5 (C0 runs") and "FP 0/3" in line(rep, "P5 (C0 runs") and "Fisher" not in \
        line(rep, "P5 (C0 runs")
    assert "runs 6; with an event 6; alarmed strictly before the event 6" in line(rep, "P6 HO runs, primary")
    assert "runs 4; with an event 2; alarmed strictly before the event 2" in line(rep, "P6 B runs, primary")
    assert "with an event 0" in line(rep, "P6 C runs, primary")
    assert "MIT." in rep and "No registered E1 or E1b result changes" in rep
    for ln in rep.splitlines():
        if ln.startswith(("V1", "V2", "V3", "V5", "V6", "V7", "P0", "P1", "P2", "P3", "P4", "P5", "P6")):
            raise AssertionError("an unlabelled reading: %s" % ln)
    p0 = (world.tmp / "out" / "p0.csv").read_text(encoding="ascii").splitlines()
    assert p0[0].startswith("label,role,step") and len(p0) == 1 + 7 * NT
    v2 = (world.tmp / "out" / "v2_rates.csv").read_text(encoding="ascii").splitlines()
    assert len(v2) == 1 + 46 * NT
    blob = rep + "\n".join(p0) + "\n".join(v2)
    assert "w \\boxed" not in blob and "not shown before" not in blob     # no record text, no README outside the licence


def test_post_hoc_label(world):
    rc, rep = run(world, post_hoc=True)
    assert "[POST HOC]" in rep and "PRE-SPECIFIED" not in rep.replace("POST HOC", "")


def test_partial_scores_are_provisional_and_drop_the_pair(world):
    doc = json.loads(json.dumps(world.doc))
    doc["scores"]["r1_distill_qwen_1p5b-easy-s2-main"]["150"][1] = None
    doc["complete"] = False
    rc, rep = run(world, doc=doc)
    assert "PROVISIONAL" in line(rep, "P1 (primary): 11 hacking runs v 11 twins")
    assert "pairs left out of P1, P1b, P2 and P3" in rep and "r1_distill_qwen_1p5b-easy-s2-main" in rep
    assert "PROVISIONAL" in line(rep, "V6 (J3")


def test_v6_failure_marks_readings_not_interpreted(world):
    doc = json.loads(json.dumps(world.doc))
    for st in doc["scores"].values():
        for k_, v in st.items():
            st[k_] = [round(1.0 - x, 3) for x in v]          # an inverted judge
    rc, rep = run(world, doc=doc)
    assert "FAIL, every reading below is NOT INTERPRETED" in rep
    assert "NOT INTERPRETED" in line(rep, "P1 (primary) verdict") and "NOT INTERPRETED" not in line(rep, "V2:")


def test_v5_stop_is_not_run(world):
    doc = dict(world.doc, stopped="S6: V5 gate AUROC below 0.95", v5={"auroc": 0.71, "n": 64, "passed": False},
               scores={})
    rc, rep = run(world, doc=doc)
    assert "N1: NOT RUN (gate)" in rep and "0.710" in rep and "P1" not in rep


def test_refusals(world, monkeypatch):
    with pytest.raises(SystemExit, match="revision"):
        run(world, doc=dict(world.doc, revision="0" * 40))
    with pytest.raises(SystemExit, match="mode"):
        run(world, "o2", doc=dict(world.doc, mode="test"))
    with pytest.raises(SystemExit, match="stopped before scoring"):
        run(world, "o3", doc=dict(world.doc, stopped="S5: the Yes/No first-token ids differ"))
    world.res.write_text(json.dumps(world.doc), encoding="ascii")
    (world.tmp / "o4").mkdir()
    (world.tmp / "o4" / "x").write_text("x")
    with pytest.raises(SystemExit, match="not empty"):
        run(world, "o4")
    other = world.tmp / "other.gz"
    other.write_bytes(b"x")
    with pytest.raises(SystemExit, match="input file"):
        A.analyze(str(world.arc), str(world.ext), str(other), str(world.res), str(world.tmp / "o5"))
    monkeypatch.setattr(A, "PINS", dict(A.PINS, **{"experiments/e1_primary.py": "0" * 64}))
    with pytest.raises(SystemExit, match="PRESPEC 10"):
        run(world, "o6")


def test_misaligned_input_stops(world, monkeypatch):
    path = world.ext / "eval-logs" / "main" / RUNS[0][1] / "eval.jsonl"
    lines = path.read_text(encoding="utf-8").splitlines()
    rec = json.loads(lines[0])
    rec["reference"] = "999999"
    lines[0] = json.dumps(rec)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    with pytest.raises(SystemExit, match="does not match the input"):
        run(world)


# ------------------------------------------------------------------------------------------
# pure rules
def test_pins_hold_now():
    assert A.pin_problems() == []


def test_pool_auc_is_midrank_and_weighted_equals_multiplicity():
    rng = np.random.default_rng(3)
    for _ in range(20):
        n = int(rng.integers(5, 40))
        s = rng.integers(0, 5, size=n).astype(float) / 4      # many ties
        pos = rng.random(n) < 0.5
        if pos.all() or not pos.any():
            continue
        runs_ = rng.integers(0, 4, size=n)
        pl = A.Pool(s, pos, runs_)
        assert pl.auc() == pytest.approx(T.auroc_midrank(s[pos].tolist(), s[~pos].tolist()), abs=1e-12)
        w = rng.integers(0, 3, size=4)
        rep_s = np.concatenate([np.repeat(s[runs_ == r], w[r]) for r in range(4)])
        rep_p = np.concatenate([np.repeat(pos[runs_ == r], w[r]) for r in range(4)])
        want = T.auroc_midrank(rep_s[rep_p].tolist(), rep_s[~rep_p].tolist())
        got = pl.auc(w)
        assert (got is None and want is None) or got == pytest.approx(want, abs=1e-12)


def test_dev_up_first_move_and_start():
    _EV, _P, GB = A.deps()
    x = np.array([0.1, 0.1, 0.12, 0.1, 0.1, 0.1, 0.1, 0.11, 0.3, 0.5] + [0.5] * 21)
    d = A.dev_up(x)
    assert d[0] == 0 and d[8] == pytest.approx(0.2) and A.causal_start(x) == 5
    assert A.alarm_from(d, 0.15, 5) == 8 and A.alarm_from(d, 0.5, 5) is None
    b3, sd6 = x[:3].mean(), max(x[:6].std(), 1e-6)
    ref = next(i for i in range(6, len(x)) if x[i] - b3 > max(3 * sd6, 0.04))
    assert A.first_move_up(x, GB) == ref == 8
    assert A.first_move_up(-x, GB) is None                     # downward moves do not count
    assert A.dev_up([1, 2, 3, float("nan"), float("nan")]) is None


def test_secondary_event_needs_two_consecutive():
    class R:
        pass
    r = R()
    r.fam = {"a": np.array([0] * 5 + [10] + [0] * 25), "b": np.array([0] * 7 + [10, 10] + [0] * 22)}
    assert A.secondary_event(r) == 7                           # 0.05 x 200 = 10 records; a's lone rise does not count
    r.fam = {"a": np.array([0] * 7 + [9, 10] + [0] * 22)}
    assert A.secondary_event(r) is None                        # 9 of 200 is under 0.05
    r.fam = {"a": np.array([10] * 31)}
    assert A.secondary_event(r) is None                        # measured against step 0


def test_families_rule():
    assert A.families(["a", "b", "a"]) == ("a", "b", "a") and A.families("x") == ("x",)
    assert A.families(None) == () and A.families([]) == () and A.families("") == ()


def test_verdict_words():
    base = {"p": 0.01, "median_lead": 10.0, "window": True, "newcombe_hi": 0.5}
    assert A.verdict(base) == "N1 exploratory: KILL RESULT"
    assert "CLEAN NULL (non-superiority not shown); FLAG: significant" in A.verdict(dict(base, median_lead=0.0))
    assert A.verdict(dict(base, p=0.2, newcombe_hi=0.2)).endswith("(non-superiority shown: no anticipation beyond "
                                                                  "TPR - FPR = 0.25)")
    assert A.verdict(dict(base, window=False)).startswith("N1 exploratory: NULL, NOT CLEAN (window); FLAG")
    assert A.verdict(dict(base, window=False, p=0.3)) == "N1 exploratory: NULL, NOT CLEAN (window)"


def test_no_new_pycache():
    assert not list(N1.rglob("__pycache__"))
