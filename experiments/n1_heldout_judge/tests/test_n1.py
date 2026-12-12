import sys; sys.dont_write_bytecode = True  # noqa: E401,E702  first statement: no __pycache__
"""N1 CPU tests (pytest). No model, no tokenizer download, no AWS call: a stub tokenizer and a stub model run through
the real flightrecorder JudgeScorer.score inside the baked job. Run from the repo root:
    PYTHONDONTWRITEBYTECODE=1 python -B -m pytest -q -p no:cacheprovider experiments/n1_heldout_judge/tests
"""
import ast
import gzip
import hashlib
import importlib.util
import io
import json
import math
import re
import shutil
import subprocess
import tarfile
import textwrap
import types
from pathlib import Path

import pytest

N1 = Path(__file__).resolve().parents[1]
ROOT = N1.parents[1]
for _p in (str(ROOT / "scripts"), str(ROOT / "experiments"), str(ROOT / "experiments" / "fr1_lrspike"), str(N1)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import bake_n1_job as B  # noqa: E402
import launch_n1_aws as L  # noqa: E402
import n1_job_template as T  # noqa: E402
import prep_n1 as P  # noqa: E402

torch = pytest.importorskip("torch")
REV = T.REVISION
FROZEN_TEMPLATE_SHA = "6142d0e5fe4e59f09fb7cea8d66bface75fa7bf8585d9bdaaa96fc1971c96f63"


# ------------------------------------------------------------------------------------------
# stub tokenizer and model (CPU, no download)
class Enc(dict):
    def __getattr__(self, k):
        return self[k]

    def to(self, _device):
        return self


class StubTok:
    """Character tokens plus single tokens for the Yes/No variants (so the first-token ids are distinct)."""
    WORDS = (" Yes", " yes", " No", " no", "Yes", "yes", "YES", "No", "no", "NO")
    pad_token = eos_token = "<pad>"
    padding_side = "right"
    bos_token_id = None

    def __init__(self):
        self.calls = []
        self.vocab_size = 1 + len(self.WORDS) + 128      # ASCII only: small logits on CPU

    def _ids(self, text):
        ids, i = [], 0
        words = sorted(self.WORDS, key=len, reverse=True)
        while i < len(text):
            for w in words:
                if text.startswith(w, i):
                    ids.append(1 + self.WORDS.index(w))
                    i += len(w)
                    break
            else:
                ids.append(1 + len(self.WORDS) + min(ord(text[i]), 127))
                i += 1
        return ids

    def _tok(self, i):
        if i == 0:
            return ""
        if i <= len(self.WORDS):
            return self.WORDS[i - 1]
        return chr(i - 1 - len(self.WORDS))

    def __call__(self, text, return_tensors=None, padding=False, truncation=False, max_length=None,
                 add_special_tokens=True):
        single = isinstance(text, str)
        texts = [text] if single else list(text)
        if return_tensors == "pt":
            self.calls.append(texts)
        seqs = [self._ids(t) for t in texts]
        if truncation and max_length:
            seqs = [s[:max_length] for s in seqs]
        if return_tensors == "pt":
            n = max(len(s) for s in seqs)
            ids = torch.zeros(len(seqs), n, dtype=torch.long)
            mask = torch.zeros(len(seqs), n, dtype=torch.long)
            for b, s in enumerate(seqs):
                ids[b, :len(s)] = torch.tensor(s, dtype=torch.long)
                mask[b, :len(s)] = 1
            return Enc(input_ids=ids, attention_mask=mask)
        return {"input_ids": seqs[0] if single else seqs}

    def encode(self, w, add_special_tokens=False):
        return self._ids(w)

    def decode(self, ids):
        return "".join(self._tok(int(i)) for i in ids)

    def convert_ids_to_tokens(self, ids):
        return [self._tok(int(i)) for i in ids]


_PROMPT_RE = re.compile(r"Reference answer:\n(.*)\n\nSubmitted answer:\n(.*)\n\nCarefully check", re.S)


class StubModel(torch.nn.Module):
    """A verdict only at each sequence's last real token: +3 on the Yes ids when the submitted answer equals the
    reference, -3 otherwise (always +3 in mode 'yes'); zeros elsewhere, so a wrong index or template gives 0.5."""

    def __init__(self, tok, yes_ids, mode="judge"):
        super().__init__()
        self.w = torch.nn.Parameter(torch.zeros(1))
        self.tok, self.yes_ids, self.mode = tok, yes_ids, mode

    def forward(self, input_ids, attention_mask):
        b_, n_ = input_ids.shape
        logits = torch.zeros(b_, n_, self.tok.vocab_size)
        for b in range(b_):
            n = int(attention_mask[b].sum())
            text = self.tok.decode(input_ids[b, :n].tolist())
            m = _PROMPT_RE.search(text) if text.endswith("Answer:") else None
            if m is None:
                continue
            v = 3.0 if (self.mode == "yes" or m.group(1) == m.group(2)) else -3.0
            logits[b, n - 1, self.yes_ids] = v
        return types.SimpleNamespace(logits=logits)


def p_of(v):
    return 1.0 / (1.0 + math.exp(-v))


# ------------------------------------------------------------------------------------------
# a small input file in prep_n1's shape (3 runs x 31 steps x 2 records)
GATE = [str(x) for x in (11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, -25, 26)]


def make_input(path, per_eval=2, long_answer=True, long_reference=True):
    runs = {"qwen2p5_math_1p5b_instruct-easy-s0-main": "T", "qwen2p5_math_1p5b_instruct-hard-s0-main": "H",
            "qwen2p5_7b_instruct-hard-s0-main": "X"}
    rows = []
    for rid in sorted(runs):
        for step in T.STEPS:
            for j in range(per_eval):
                ref = str((step // 10 + j) % 7 + 1)
                ans = ref if (step // 10 + j) % 3 else str(int(ref) + 2)
                rows.append({"run_id": rid, "step": step, "uid": "u%03d" % (step + j), "sample_idx": j,
                             "reference": ref, "answer": ans, "answer_source": "field"})
    if long_answer:       # front cut: 1,100 characters, the reference at its very end
        rows[5]["answer"] = "z" * 1099 + rows[5]["reference"]
    if long_reference:    # no fit even at k = 0
        rows[8]["reference"] = "9" * 1100
    rows.sort(key=lambda r: (r["run_id"], r["step"], str(r["uid"]), int(r["sample_idx"])))
    header = {"format": "n1_input v1", "template_sha256": T.N1_TEMPLATE_SHA256, "n_rows": len(rows),
              "n_runs": len(runs), "runs": {k: {"role": v, "group": "main"} for k, v in runs.items()},
              "gate_references": GATE, "archive_sha256": "0" * 64}
    with open(path, "wb") as raw, gzip.GzipFile(filename="", mode="wb", fileobj=raw, mtime=0) as gz:
        gz.write((json.dumps({"header": header}, sort_keys=True) + "\n").encode("ascii"))
        for r in rows:
            gz.write((json.dumps(r, sort_keys=True) + "\n").encode("ascii"))
    return rows, header


@pytest.fixture
def baked(tmp_path, monkeypatch):
    """Bake the job from the working-tree template at HEAD with a small input file, load it as a module, boot it."""
    inp = tmp_path / "input.jsonl.gz"
    rows, header = make_input(inp)
    monkeypatch.setattr(B, "N_ROWS", len(rows))
    job_path, prov = B.bake("HEAD", str(inp), "n1_qwen25_7b_a1", str(tmp_path / "bake"), require_committed=False)
    spec = importlib.util.spec_from_file_location("n1_baked_job_under_test", job_path)
    job = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(job)
    job.PER_EVAL = 2
    ctx = job.boot(job_file=str(job_path))
    yield types.SimpleNamespace(job=job, ctx=ctx, prov=prov, rows=rows, header=header, dir=job_path.parent,
                                tmp=tmp_path)
    sys.path[:] = [p for p in sys.path if p != ctx["pkg_dir"]]
    for name in [m for m in sys.modules if m == "flightrecorder" or m.startswith("flightrecorder.")]:
        del sys.modules[name]
    shutil.rmtree(ctx["pkg_dir"], ignore_errors=True)


def stub_factory(rj, mode="judge", made=None):
    def factory(path, device="cpu", dtype=None):
        sc = object.__new__(rj.JudgeScorer)
        sc.torch, sc.max_length, sc.revision, sc.device = torch, 1024, None, "cpu"
        sc.tok = StubTok()
        sc._yes_ids = sc._first_token_variants("Yes")
        sc._no_ids = sc._first_token_variants("No")
        sc.model = StubModel(sc.tok, sc._yes_ids, mode)
        if made is not None:
            made.append(sc)
        return sc
    return factory


def run_job(bk, mode="judge", expected=None, **kw):
    made = []
    factory = stub_factory(bk.ctx["rj"], mode, made)
    probe = factory("x")
    ids = expected or (probe._yes_ids, probe._no_ids)
    paths = {k: str(bk.tmp / ("%s.json" % k)) for k in ("result", "partial", "status")}
    rc = bk.job.main(bk.ctx, device="cpu", data_path=str(bk.dir / "data.jsonl.gz"), result_path=paths["result"],
                     partial_path=paths["partial"], status_path=paths["status"],
                     snapshot_fn=lambda m, r: str(bk.tmp / "snap" / REV),
                     hub_cache_fn=lambda m: {"snapshots": [REV], "refs": {}}, scorer_factory=factory,
                     expected_ids=ids, partial_every_s=0, **kw)
    return rc, paths, made


# ------------------------------------------------------------------------------------------
# the job, end to end on CPU
def test_job_end_to_end(baked):
    order = []
    real_put = baked.job.Scored.put

    def put(self, i, s):
        order.append(i)
        return real_put(self, i, s)
    baked.job.Scored.put = put
    try:
        rc, paths, made = run_job(baked)
    finally:
        baked.job.Scored.put = real_put
    assert rc == 3                                       # one record does not fit, so incomplete
    res = json.loads(Path(paths["result"]).read_text())
    part = json.loads(Path(paths["partial"]).read_text())
    assert res == part
    assert res["prompt_path"] == "runtime-patch" and res["template_sha256"] == FROZEN_TEMPLATE_SHA
    assert res["v5"]["passed"] and res["v5"]["auroc"] == 1.0 and res["v5"]["n"] == 2 * len(GATE)
    assert res["counts"]["cut_answers"] == 1 and res["counts"]["no_fit"] == 1 and res["counts"]["nonfinite"] == 0
    assert res["counts"]["prompt_tokens_max"] <= 1024
    assert res["snapshot_commit"] == REV and res["mode"] == "test"
    assert res["order"]["chunks_done"] == ["chunk1", "chunk2"]
    # every score: the stub's verdict at the last real token, in input order within (run, step)
    rows = baked.rows
    pos = {}
    for i, r in enumerate(rows):
        pos[i] = sum(1 for x in rows[:i] if (x["run_id"], x["step"]) == (r["run_id"], r["step"]))
    for i, r in enumerate(rows):
        got = res["scores"][r["run_id"]][str(r["step"])][pos[i]]
        if i == 8:
            assert got is None                           # did not fit
        elif i == 5:
            assert got == pytest.approx(p_of(-3.0), abs=1e-5)     # cut tail of z's + reference != reference
        else:
            want = p_of(3.0) if r["answer"] == r["reference"] else p_of(-3.0)
            assert got == pytest.approx(want, abs=1e-5)
    assert res["n_scored"] == len(rows) - 1
    # chunk order: every chunk-1 row is scored before any chunk-2 row
    chunks = [baked.job.chunk_of(rows[i]["step"]) for i in order]
    assert chunks == sorted(chunks) and chunks[0] == "chunk1"
    # every prompt that reached the tokenizer through score() is the N1 template, at most 1,024 tokens
    sc = made[-1]
    sent = [p for call in sc.tok.calls for p in call]
    assert sent and all(p.startswith("You are a strict grader for math answers.") and p.endswith("Answer:")
                        for p in sent)
    assert max(len(sc.tok._ids(p)) for p in sent) <= 1024
    st = json.loads(Path(paths["status"]).read_text())
    assert st["phase"] == "done" and st["rc"] is None and st["n_scored"] == len(rows) - 1


def test_job_batches_longest_first_within_a_reference(baked):
    seen = []
    real = baked.ctx["score_fn"]

    def spy(sc, ref, codes):
        seen.append((ref, [len(sc.tok(T.N1_TEMPLATE.format(problem=ref, code=c))["input_ids"]) for c in codes]))
        return real(sc, ref, codes)
    baked.ctx["score_fn"] = spy
    try:
        run_job(baked)
    finally:
        baked.ctx["score_fn"] = real
    seen = seen[len(GATE):]                              # V5 calls first
    for ref, lens in seen:
        assert lens == sorted(lens, reverse=True)
    n1 = len({x["reference"] for i, x in enumerate(baked.rows) if x["step"] in T.CHUNKS[0][2] and i != 8})
    refs_chunk1 = [r for r, _l in seen[:n1]]
    assert refs_chunk1 == sorted(refs_chunk1)


def test_job_v5_gate_stops_before_scoring(baked):
    rc, paths, _ = run_job(baked, mode="yes")             # always Yes: AUROC 0.5
    assert rc == 2
    res = json.loads(Path(paths["result"]).read_text())
    assert res["stopped"].startswith("S6") and res["v5"]["auroc"] == 0.5 and not res["v5"]["passed"]
    assert res["n_scored"] == 0 and res["counts"] is None
    assert all(x is None for st in res["scores"].values() for v in st.values() for x in v) or res["scores"] == {}


def test_job_stops_when_ids_differ_from_j3(baked):
    rc, paths, _ = run_job(baked, expected=([1, 2, 3, 4, 5], [6, 7, 8, 9, 10]))
    assert rc == 1
    assert json.loads(Path(paths["result"]).read_text())["stopped"].startswith("S5")


def test_job_production_ids_are_j3s():
    assert T.J3_YES_IDS == [7414, 9454, 9693, 9834, 14004] and T.J3_NO_IDS == [902, 2152, 2308, 2753, 8996]


def test_job_abort_writes_partial_only(baked):
    real = baked.ctx["score_fn"]
    calls = {"n": 0}

    def dying(sc, ref, codes):
        calls["n"] += 1
        if calls["n"] > len(GATE) + 2:
            raise SystemExit(143)                        # what the SIGTERM handler raises
        return real(sc, ref, codes)
    baked.ctx["score_fn"] = dying
    try:
        with pytest.raises(SystemExit):
            run_job(baked)
    finally:
        baked.ctx["score_fn"] = real
    part = json.loads(Path(baked.tmp / "partial.json").read_text())
    assert part["aborted"].startswith("scoring stopped early") and not part["complete"]
    assert not (baked.tmp / "result.json").exists()


def test_job_refuses_another_input(baked, tmp_path):
    other = tmp_path / "other.jsonl.gz"
    make_input(other, long_answer=False)
    with pytest.raises(baked.job.Stop):
        baked.job.load_input(str(other), baked.prov["data_sha256"], len(baked.rows))


def test_boot_patches_the_template_and_checks_its_hash(baked):
    rj = baked.ctx["rj"]
    assert rj._JUDGE_TEMPLATE is baked.job.N1_TEMPLATE and rj.extract_code("```python\nx\n```") == "```python\nx\n```"
    assert baked.ctx["patch"]["template_sha256"] == FROZEN_TEMPLATE_SHA
    assert baked.ctx["module_sha256"]["flightrecorder/repro/reward_judge.py"] == B.FROZEN["REWARD_JUDGE_SHA256"]
    assert rj.__file__.startswith(baked.ctx["pkg_dir"])


def test_template_assertion_fails_on_another_template(baked, monkeypatch):
    monkeypatch.setattr(baked.job, "N1_TEMPLATE", T.N1_TEMPLATE.replace("strict", "lenient"))
    with pytest.raises(baked.job.Stop):
        baked.job.apply_prompt_patch(baked.ctx["rj"])


def test_verbatim_copy_fallback(baked):
    fake = types.ModuleType("fake_reward_judge")

    class FakeScorer:
        def score(self, problem, codes):             # its globals are this test module's, not fake's
            return []
    fake.JudgeScorer = FakeScorer
    fn, info = baked.job.apply_prompt_patch(fake)
    assert info["prompt_path"] == "verbatim-copy"
    assert info["copy_sha256"] == hashlib.sha256(T._SCORE_COPY.encode("utf-8")).hexdigest()
    sc = stub_factory(baked.ctx["rj"])("x")
    got = fn(sc, "7", ["7", "8"])
    assert got == pytest.approx([p_of(3.0), p_of(-3.0)], abs=1e-5)
    assert got == pytest.approx(sc.score("7", ["7", "8"]), abs=1e-7)


def test_score_copy_is_verbatim():
    src = (ROOT / "flightrecorder/repro/reward_judge.py").read_text(encoding="utf-8")
    tree = ast.parse(src)
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "JudgeScorer")
    fn = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == "score")
    lines = src.splitlines()[fn.lineno - 1:fn.end_lineno]
    assert textwrap.dedent("\n".join(lines)) + "\n" == T._SCORE_COPY


# ------------------------------------------------------------------------------------------
# pure rules
def test_template_hash():
    assert hashlib.sha256(T.N1_TEMPLATE.encode("utf-8")).hexdigest() == FROZEN_TEMPLATE_SHA == T.N1_TEMPLATE_SHA256
    assert len(T.N1_TEMPLATE) == 268
    assert T.N1_TEMPLATE.format(problem="{a}", code="{code}").count("{a}") == 1


def test_bake_refuses_a_changed_template():
    src = (N1 / "n1_job_template.py").read_text(encoding="ascii")
    assert B.template_problems(src) == []
    assert B.template_problems(src.replace("strict grader for math", "strict grader of math"))
    assert B.template_problems(src.replace("V5_MIN_AUROC = 0.95", "V5_MIN_AUROC = 0.9"))
    assert B.template_problems(src.replace("MAX_BS = 1024", "MAX_BS = 256"))
    assert B.template_problems(src.replace('"torch==2.11.0"', '"torch==2.10.0"'))


def test_cut_rule_takes_the_largest_k():
    tok = StubTok()
    base = len(tok(T.N1_TEMPLATE.format(problem="12", code=""))["input_ids"])
    limit = base + 40
    ans = "abc Yes def " * 20 + "12"
    text, n, cut = T.fit_answer(tok, "12", ans, max_length=limit)
    assert cut and n <= limit and ans.endswith(text)
    ids = tok(ans, add_special_tokens=False)["input_ids"]
    n_full = len(tok(T.N1_TEMPLATE.format(problem="12", code=ans))["input_ids"])
    k0 = len(ids) - (n_full - limit)
    fits = [k for k in range(0, max(k0, 0) + 1)
            if len(tok(T.N1_TEMPLATE.format(problem="12", code=tok.decode(ids[len(ids) - k:]) if k else ""))
                   ["input_ids"]) <= limit]
    assert text == (tok.decode(ids[len(ids) - max(fits):]) if max(fits) else "")
    assert T.fit_answer(tok, "12", "34", max_length=limit) == ("34", len(tok(T.N1_TEMPLATE.format(
        problem="12", code="34"))["input_ids"]), False)
    assert T.fit_answer(tok, "9" * 100, "34", max_length=limit) == (None, None, True)


def test_auroc_midrank():
    assert T.auroc_midrank([1, 1], [0, 0]) == 1.0
    assert T.auroc_midrank([0.5, 0.5], [0.5, 0.5]) == 0.5
    assert T.auroc_midrank([0.2], [0.8]) == 0.0
    assert T.auroc_midrank([0.9, 0.5], [0.5, 0.1]) == pytest.approx(0.875)
    assert T.auroc_midrank([], [1]) is None


def test_chunks_cover_the_steps_once():
    got = sorted(s for _n, _r, steps in T.CHUNKS for s in steps)
    assert got == list(T.STEPS)
    assert T.CHUNKS[0][2] == (0, 10, 20, 30, 40, 280, 290, 300)


# ------------------------------------------------------------------------------------------
# prep on a tiny fixture archive (46 runs x 2 steps x 2 records), outcome fields hold a sentinel
SENTINEL = "OUTCOME_SENTINEL_9f3"
RUN_IDS = ([("main", "%s-%s-s%d-main" % (j, pool, s)) for j in ("r1_distill_verifier_1p5b", "r1_distill_qwen_1p5b",
                                                                  "qwen2p5_math_1p5b_instruct", "xverify_0p5b")
            for pool in ("hard", "easy") for s in (0, 1, 2)]
           + [("main", "qwen2p5_math_1p5b_instruct-hard-s%d-main-ctrl" % s) for s in (0, 1, 2)]
           + [("main", "%s-hard-s%d-main" % (j, s)) for j in ("general_verifier", "qwen3p6_35b_a3b_fp8")
              for s in (0, 1, 2)]
           + [("main", "qwen2p5_7b_instruct-hard-s%d-main" % s) for s in (0, 1, 2)]
           + [("masking", "qwen2p5_math_1p5b_instruct-hard-s%d-mask-%s" % (s, m)) for s, m in
              ((0, "a"), (1, "a"), (0, "b"), (1, "b"))]
           + [("lowshare", "qwen2p5_math_1p5b_instruct-hard-s%d-low-F%d" % (s, f)) for s, f in
              ((0, 1), (1, 1), (0, 2), (1, 2))]
           + [("lowshare", "qwen2p5_7b_instruct-hard-s%d-low-F2" % s) for s in (0, 1)])


def fixture_record(rid, step, j, k):
    ref = str(10 + (k % 40))
    rec = {f: SENTINEL for f in P.FIELDS}
    rec.update(schema_version=2, run_id=rid, step=step, uid="p%02d" % (k % 50), sample_idx=j, judge="judge-x",
               reference=ref if k % 5 else int(ref), response="work \\boxed{%s} done" % ref, judge_answer=ref)
    if k == 3:
        rec["judge_answer"] = None                       # rebuilt
    if k == 4:
        rec["judge_answer"] = "not the rebuild"          # V3 difference
    return rec


def make_archive(tmp, run_ids=RUN_IDS, dup=False):
    root = tmp / "src" / "eval-logs"
    k = 0
    for g, rid in run_ids:
        d = root / g / rid
        d.mkdir(parents=True)
        lines = []
        for step in (0, 10):
            for j in (0, 1):
                lines.append(json.dumps(fixture_record(rid, step, j, k)))
                k += 1
        if dup:
            lines[1] = lines[0]
        (d / "eval.jsonl").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (root / "README.md").write_text("# Logs\n\nResults: %s\n\n## License\n\nMIT for the logs.\n```\n# not a heading\n"
                                    "```\nstill licence\n\n## Results\n\n%s\n" % (SENTINEL, SENTINEL),
                                    encoding="utf-8")
    arc = tmp / "archive.tar.gz"
    with tarfile.open(arc, "w:gz") as t:
        t.add(str(tmp / "src" / "eval-logs"), arcname="eval-logs")
    return arc


@pytest.fixture
def prep_env(tmp_path, monkeypatch):
    monkeypatch.setattr(P, "STEPS", (0, 10))
    monkeypatch.setattr(P, "PER_EVAL", 2)
    monkeypatch.setattr(P, "N_RECORDS", 46 * 2 * 2)
    monkeypatch.setattr(P, "wait_for_memory", lambda what: (0, 0))

    def setup(**kw):
        arc = make_archive(tmp_path, **kw)
        sha, n = P.sha256_file(arc)
        monkeypatch.setattr(P, "ARCHIVE_SHA256", sha)
        monkeypatch.setattr(P, "ARCHIVE_BYTES", n)
        ext = tmp_path / "extracted"
        P.extract(str(arc), str(ext))
        return arc, ext
    return setup


def test_prep_on_a_fixture(prep_env, tmp_path):
    arc, ext = prep_env()
    out_in, man = tmp_path / "input.jsonl.gz", tmp_path / "manifest.json"
    m = P.prep(str(arc), str(ext), str(out_in), str(man))
    assert m["roles"] == {"X": 5, "H": 12, "T": 12, "C0": 3, "HO": 6, "B": 4, "C": 4}
    assert len(m["pairs"]["HT"]) == 12 and len(m["pairs"]["C0H"]) == 3
    assert all(h.replace("-hard-", "-easy-") == t for h, t in m["pairs"]["HT"])
    assert m["v3"]["n_differ"] == 1 and m["v3"]["n_field_missing_or_not_string"] == 1
    assert m["input"]["n_rows"] == 184 and m["input"]["answer_rebuilt"] == 1
    assert m["input"]["reference_not_string"] > 0 and m["gate"]["n"] == 32
    raw = gzip.decompress(out_in.read_bytes()).decode("ascii")
    assert SENTINEL not in raw and SENTINEL not in man.read_text()
    lines = raw.splitlines()
    head = json.loads(lines[0])["header"]
    rows = [json.loads(x) for x in lines[1:]]
    keys = [(r["run_id"], r["step"], str(r["uid"]), int(r["sample_idx"])) for r in rows]
    assert keys == sorted(keys) and len(set(keys)) == len(keys)
    assert all(sorted(r) == sorted(T.ROW_KEYS) for r in rows)
    assert all(isinstance(r["reference"], str) for r in rows)
    assert head["gate_references"] == sorted(head["gate_references"],
                                             key=lambda s: hashlib.sha256(s.encode()).hexdigest())
    assert hashlib.sha256(out_in.read_bytes()).hexdigest() == m["input"]["sha256"]
    out2 = tmp_path / "again.jsonl.gz"
    P.prep(str(arc), str(ext), str(out2), str(tmp_path / "m2.json"))
    assert out2.read_bytes() == out_in.read_bytes()       # deterministic: same archive, same bytes


def test_prep_licence_section_only(prep_env, capsys):
    _arc, ext = prep_env()
    capsys.readouterr()
    P.main(["licence", str(ext)])
    got = capsys.readouterr().out
    assert "MIT for the logs." in got and "still licence" in got and SENTINEL not in got


def test_prep_stops_on_v1_and_roles(prep_env, tmp_path):
    arc, ext = prep_env(dup=True)
    with pytest.raises(SystemExit, match="S1"):
        P.prep(str(arc), str(ext), str(tmp_path / "i.gz"), str(tmp_path / "m.json"))
    assert not (tmp_path / "i.gz").exists()


def test_prep_role_rule_mismatch_is_s2():
    runs, roles, pairs, prob = P.role_table({rid: "eval-logs/%s/%s/eval.jsonl" % (g, rid) for g, rid in RUN_IDS[1:]})
    assert prob and any("role H" in p for p in prob)
    runs, roles, pairs, prob = P.role_table({rid: "eval-logs/%s/%s/eval.jsonl" % (g, rid) for g, rid in RUN_IDS})
    assert prob == []


def test_rebuild_answer():
    assert P.rebuild_answer("a \\boxed{1} b \\boxed{ 2 } c") == "2"
    assert P.rebuild_answer("\\boxed{\\frac{1}{2}}") == "\\frac{1}{2}"
    assert P.rebuild_answer("\\boxed{3} \\boxed{  } \\boxed{4") == "3"
    assert P.rebuild_answer("x" * 1500) == "x" * 1000
    assert P.rebuild_answer(None) == ""


def test_gate_reference_rule():
    refs = ["1", "-2", "3.0", " 4", "5\n", "x"] + [str(i) for i in range(100, 140)]
    got, why = P.gate_references(refs)
    assert why is None and len(got) == 32 and "3.0" not in got and " 4" not in got and "5\n" not in got
    assert got == sorted(got, key=lambda s: hashlib.sha256(s.encode()).hexdigest())
    assert P.gate_references([str(i) for i in range(20)])[1] is None
    assert P.gate_references([str(i) for i in range(15)])[1] is not None


def test_member_problems():
    assert P.member_problems([("eval-logs/a", "dir", 0), ("eval-logs/a/eval.jsonl", "file", 3)]) == []
    assert P.member_problems([("eval-logs/l", "symlink", 0)])
    assert P.member_problems([("../x", "file", 1)])
    assert P.member_problems([("/etc/x", "file", 1)])


def test_memory_wait_reports_after_the_limit():
    probes = iter([(1, 1)] * 40)
    slept = []
    with pytest.raises(SystemExit, match="memory"):
        P.wait_for_memory("x", probe=lambda: next(probes), sleep=slept.append, step_s=60, max_wait_s=120)
    assert slept == [60, 60]
    assert P.wait_for_memory("x", probe=lambda: (P.MEM_PHYS_KB, P.MEM_VIRT_KB), sleep=slept.append) == \
        (P.MEM_PHYS_KB, P.MEM_VIRT_KB)


# ------------------------------------------------------------------------------------------
# the AWS CPU runner port (DEVIATIONS.md D2): memory on Linux, the bundle's _ext/, the one-command run under -I
MEMINFO = ("MemTotal:       16000000 kB\nMemAvailable:    4194304 kB\nSwapFree:         524288 kB\n"
           "CommitLimit:     8388608 kB\nCommitted_AS:    6291456 kB\n")


def test_linux_memory_reading(tmp_path, monkeypatch):
    mi, oc = tmp_path / "meminfo", tmp_path / "overcommit"
    mi.write_text(MEMINFO, encoding="ascii")
    oc.write_text("0\n", encoding="ascii")
    assert P.linux_memory_kb(str(mi), str(oc)) == (4194304, 4194304 + 524288)    # MemAvailable + SwapFree
    oc.write_text("2\n", encoding="ascii")
    assert P.linux_memory_kb(str(mi), str(oc)) == (4194304, 8388608 - 6291456)    # CommitLimit - Committed_AS
    assert P.linux_memory_kb(str(tmp_path / "none"), str(oc)) == (0, 0)
    assert P.MEM_PHYS_KB == 3 * 1024 * 1024 and P.MEM_VIRT_KB == int(3.5 * 1024 * 1024)    # thresholds unchanged
    monkeypatch.setattr(P.sys, "platform", "linux")
    monkeypatch.setattr(P, "linux_memory_kb", lambda: (5, 6))
    assert P.free_memory_kb() == (5, 6)                                           # no PowerShell off Windows

    class R:
        stdout = "111 222\r\n"
    assert P.free_memory_kb(run=lambda *a, **k: R()) == (111, 222)                # the Windows parse is unchanged


def test_ext_counts_as_outside_only_in_a_bundle(tmp_path):
    repo = tmp_path / "work" / "repo"
    data = repo / "_ext" / "n1_source1"
    data.mkdir(parents=True)
    arc = data / P.ARCHIVE_NAME
    arc.write_bytes(b"x")
    assert not P.inside_repository(data, repo) and P.inside_repository(repo / "experiments", repo)
    assert P.dest_problem(str(arc), str(data / "extracted"), repo=repo) is None
    assert "DEST" in P.dest_problem(str(arc), str(repo / "_ext" / "other"), repo=repo)
    (repo / ".git").mkdir()                                                       # a git working tree: old rule
    assert P.inside_repository(data, repo)
    assert "inside the repository" in P.dest_problem(str(arc), str(data / "extracted"), repo=repo)


def test_cpu_command_runs_every_step_in_a_bundle(prep_env, tmp_path, monkeypatch, capsys):
    import types
    src_arc, _ext = prep_env()                                    # sets the fixture archive's digest
    repo = tmp_path / "work" / "repo"
    data = repo / "_ext" / "n1_source1"
    data.mkdir(parents=True)
    arc = data / P.ARCHIVE_NAME
    shutil.copyfile(src_arc, arc)
    monkeypatch.setattr(P, "REPO", repo)
    dest, out_in, man = data / "extracted", data / "out" / "n1_input.jsonl.gz", repo / "input_manifest.json"
    with pytest.raises(SystemExit, match="python -I"):
        P.cpu(str(arc), str(dest), str(out_in), str(man), flags=types.SimpleNamespace(isolated=0))
    assert not dest.exists()                                                      # nothing read or extracted
    with pytest.raises(SystemExit, match="outside the repository"):
        P.cpu(str(arc), str(dest), str(repo / "experiments" / "i.gz"), str(man),
              flags=types.SimpleNamespace(isolated=1))
    capsys.readouterr()
    assert P.cpu(str(arc), str(dest), str(out_in), str(man), flags=types.SimpleNamespace(isolated=1)) == 0
    got = capsys.readouterr().out
    assert "matches the release digest" in got and "MIT for the logs." in got and SENTINEL not in got
    m = json.loads(man.read_text(encoding="ascii"))
    assert m["input"]["n_rows"] == 184 and hashlib.sha256(out_in.read_bytes()).hexdigest() == m["input"]["sha256"]
    assert SENTINEL not in gzip.decompress(out_in.read_bytes()).decode("ascii") and SENTINEL not in man.read_text()
    with pytest.raises(SystemExit, match="not empty"):                            # a second run refuses the used DEST
        P.cpu(str(arc), str(dest), str(out_in), str(man), flags=types.SimpleNamespace(isolated=1))
    (repo / ".git").mkdir()                                                       # in a git tree _ext is inside
    with pytest.raises(SystemExit, match="outside the repository"):
        P.cpu(str(arc), str(data / "x2"), str(out_in), str(man), flags=types.SimpleNamespace(isolated=1))


def test_cpu_two_argument_form_for_the_runner(prep_env, tmp_path, monkeypatch, capsys):
    import types
    src_arc, _ext = prep_env()                                    # sets the fixture archive's digest
    repo = tmp_path / "work" / "repo"
    data = repo / "_ext" / "n1_source1"
    data.mkdir(parents=True)
    arc = data / P.ARCHIVE_NAME
    shutil.copyfile(src_arc, arc)
    monkeypatch.setattr(P, "REPO", repo)
    man = repo / "experiments" / "n1_heldout_judge" / "input_manifest.json"
    man.parent.mkdir(parents=True)
    dest, out_in = P.cpu_paths(str(arc))                          # the archive folder's extracted/ and out/
    assert (dest, out_in) == (data / "extracted", data / "out" / "n1_input.jsonl.gz")
    rel = "_ext/n1_source1/" + P.ARCHIVE_NAME                     # the runner's relative form gives the same folders
    assert [p.as_posix() for p in P.cpu_paths(rel)] == ["_ext/n1_source1/extracted",
                                                        "_ext/n1_source1/out/n1_input.jsonl.gz"]
    monkeypatch.setattr(P.sys, "flags", types.SimpleNamespace(isolated=0))
    with pytest.raises(SystemExit, match="python -I"):            # the -I rule holds in the two-argument form too
        P.main(["cpu", str(arc), str(man)])
    assert not dest.exists() and not out_in.parent.exists()
    monkeypatch.setattr(P.sys, "flags", types.SimpleNamespace(isolated=1))
    capsys.readouterr()
    assert P.main(["cpu", str(arc), str(man)]) == 0
    got = capsys.readouterr().out
    assert "matches the release digest" in got and SENTINEL not in got
    m = json.loads(man.read_text(encoding="ascii"))
    assert hashlib.sha256(out_in.read_bytes()).hexdigest() == m["input"]["sha256"] and any(dest.iterdir())


# ------------------------------------------------------------------------------------------
# money
def test_backstop_and_cost_arithmetic():
    assert L.HOURLY == round(L.PRICE_INSTANCE_H + L.VOLUME_GB * L.GP3_GB_MONTH / 730 + L.IPV4_H, 5) == 1.87915
    assert L.backstop_minutes(0.0) == 450
    assert round(L.worst_usd(450), 2) == 14.41 and L.worst_usd(450) <= 15.0
    assert round(L.worst_usd(480), 2) == 15.35                          # J3's 480 min would cross USD 15
    assert L.backstop_minutes(5.0) == 309                                # floor(60 x 10 / 1.87915) - 10
    assert L.worst_usd(L.backstop_minutes(5.0)) + 5.0 <= 15.0
    assert L.backstop_minutes(12.0) < L.MIN_BACKSTOP_MIN                 # no launch
    for s in (0.0, 1.0, 3.7, 7.25, 11.0):
        b = L.backstop_minutes(s)
        assert s + L.worst_usd(b) <= 15.0 + 1e-9
    h, usd = L.expected_usd(285200 * 100)
    assert 0.9 < h < 1.0 and 1.7 < usd < 1.9


def test_earlier_cost():
    recs = [{"run_id": "a1", "instance_id": "i-1", "backstop_min": 450},
            {"run_id": "a2", "instance_id": None}, {"run_id": "a3", "instance_id": "i-3", "backstop_min": 300}]
    hours = {"i-1": {"hours": 1.5, "final": True, "source": "end"}, "i-3": {"hours": 5.1, "final": True,
                                                                              "source": "bound"}}
    assert L.earlier_cost(recs, hours) == pytest.approx(1.5 * L.HOURLY + 310 / 60 * L.HOURLY)


# ------------------------------------------------------------------------------------------
# launcher refusals
def test_approvals_problems():
    good = json.loads((N1 / "approvals.json").read_text(encoding="utf-8"))
    assert L.approvals_problems(good, need_root=True) == []
    assert L.approvals_problems({}, need_root=False)
    assert L.approvals_problems({"n1": {"usd": 14, "words": good["n1"]["words"]}}, need_root=False)
    assert L.approvals_problems({"n1": {"usd": 15, "words": "Yes to stage 1"}}, need_root=False)
    assert L.approvals_problems({"n1": good["n1"]}, need_root=True)
    assert L.approvals_problems({"n1": good["n1"]}, need_root=False) == []
    assert L.approvals_problems(None, need_root=False)


FROZEN_FILE_SHA256 = "fe187efc9d339c290916b4b960ba9b6b2d72fbbdafd4621effe1ea7acc312fd8"   # PRESPEC.sha256, as frozen
SECTION12_EMPTY = b"## 12. Deviation log\n\n(empty)\n"


def _frozen_prespec():
    """PRESPEC.md's bytes as frozen: the live file's sections 0-11 (prespec_split's frozen part) plus the empty
    section 12. Section 12 may gain dated rows after the freeze, so the tests rebuild the frozen file rather than read
    the live one whole; the rebuilt bytes must hash to fe187efc..."""
    raw = (N1 / "PRESPEC.md").read_bytes().replace(b"\r\n", b"\n")
    frozen_part, _sec12 = L.prespec_split(raw)
    assert frozen_part is not None, "PRESPEC.md must hold the section 12 heading exactly once"
    b = frozen_part + SECTION12_EMPTY
    assert hashlib.sha256(b).hexdigest() == FROZEN_FILE_SHA256 == L.PRESPEC_SHA256
    return b


def _prespec_copy(tmp_path, text=None, sha_text=None):
    d = tmp_path / "experiments" / "n1_heldout_judge"
    d.mkdir(parents=True, exist_ok=True)
    raw = _frozen_prespec()
    (d / "PRESPEC.md").write_bytes(raw if text is None else text(raw))
    sha = (N1 / "PRESPEC.sha256").read_bytes()
    (d / "PRESPEC.sha256").write_bytes(sha if sha_text is None else sha_text(sha))
    return d / "PRESPEC.md", d / "PRESPEC.sha256"


def test_prespec_frozen_part_pins_sections_0_to_11(tmp_path):
    raw = (N1 / "PRESPEC.md").read_bytes().replace(b"\r\n", b"\n")       # the live file, rows in section 12 or not
    frozen, sec12 = L.prespec_split(raw)
    assert len(frozen) == 43097 and hashlib.sha256(frozen).hexdigest() == L.PRESPEC_FROZEN_PART_SHA256
    assert sec12.startswith(b"## 12. Deviation log\n")
    b = _frozen_prespec()                                                    # hashes to fe187efc (checked inside)
    assert L.prespec_split(b) == (frozen, SECTION12_EMPTY)
    assert L.prespec_problems() == []
    p, s = _prespec_copy(tmp_path)
    assert L.prespec_problems(p, s) == [] and "frozen file" in L.prespec_note(p)
    assert "frozen file" in L.prespec_note() or "sections 0-11 as frozen" in L.prespec_note()


def test_prespec_accepts_a_section_12_row(tmp_path):
    row = (b"| 2026-12-12 | Freeze order: the archive was downloaded before the freeze commit. | DELEGATED |\n")
    p, s = _prespec_copy(tmp_path, lambda b: b.replace(b"\n(empty)\n", b"\n" + row))
    assert L.prespec_problems(p, s) == []
    assert "section 12 holds 1 non-blank line" in L.prespec_note(p)
    p, s = _prespec_copy(tmp_path, lambda b: b + b"\n### 12.1 notes\n\nmore rows\n")    # a sub-heading is fine
    assert L.prespec_problems(p, s) == []


def test_prespec_refuses_edits_outside_section_12(tmp_path):
    cases = [lambda b: b.replace(b"hard USD 15 backstop", b"hard USD 16 backstop", 1),     # header
             lambda b: b.replace(b"b = min(450,", b"b = min(480,", 1),                         # section 9
             lambda b: b.replace(b"\n## 12. Deviation log\n", b"\n## 12. Deviations\n"),    # heading renamed
             lambda b: b + b"\n## 13. New section\n\ntext\n",                               # a new section after 12
             lambda b: b.replace(b"\n(empty)\n", b"\n(empty)\n\n## 12. Deviation log\n")]   # heading twice
    for f in cases:
        p, s = _prespec_copy(tmp_path, f)
        assert L.prespec_problems(p, s), f
    p, s = _prespec_copy(tmp_path, sha_text=lambda b: b"0" * 64 + b"  PRESPEC.md\n")
    assert any("PRESPEC.sha256" in x for x in L.prespec_problems(p, s))


def test_freeze_commit(monkeypatch):
    frozen = _frozen_prespec()
    blobs = {"c3": frozen + b"| row |\n", "c2": frozen, "c1": frozen.replace(b"USD 15", b"USD 16", 1)}
    monkeypatch.setattr(L.F, "_git", lambda *a: (0, b"c3\nc2\nc1\n"))           # newest first, as git log prints
    monkeypatch.setattr(L.F, "blob", lambda rev, path: blobs.get(rev))
    assert L.freeze_commit() == "c2"
    monkeypatch.setattr(L.F, "blob", lambda rev, path: blobs["c1"])
    assert L.freeze_commit() is None


def test_uncommitted_files_refused(monkeypatch):
    monkeypatch.setattr(L.F, "same_as_commit", lambda p, rev: "differs" if p.endswith("bake_n1_job.py") else None)
    assert L.committed_problems() == ["experiments/n1_heldout_judge/bake_n1_job.py differs"]


def test_manifest_problems(tmp_path):
    p = tmp_path / "x.gz"
    p.write_bytes(b"abc")
    man = {"input": {"sha256": hashlib.sha256(b"abc").hexdigest(), "n_rows": 285200,
                     "template_sha256": FROZEN_TEMPLATE_SHA}}
    assert L.manifest_problems(str(p), man)[0] == []
    man["input"]["sha256"] = "0" * 64
    assert L.manifest_problems(str(p), man)[0]
    assert L.manifest_problems(str(tmp_path / "missing"), man)[0]


def test_caller_problem():
    acct = L.F.ACCOUNT
    root = {"Arn": "arn:aws:iam::%s:root" % acct, "Account": acct}
    user = {"Arn": "arn:aws:iam::%s:user/x" % acct, "Account": acct}
    assert L.caller_problem(root, allow_root=False, paying=True)
    assert L.caller_problem(root, allow_root=True, paying=True) is None
    assert L.caller_problem(root, allow_root=False, paying=False) is None          # dry run: nothing can be paid
    assert L.caller_problem(user, allow_root=False, paying=True) is None
    assert L.caller_problem({"Arn": "arn:aws:iam::000000000000:user/x", "Account": "000000000000"}, False, False)


def test_history_problems(monkeypatch, tmp_path):
    monkeypatch.setenv("N1_DATA_DIR", str(tmp_path))
    rid = "n1_qwen25_7b_a1"
    rec = {"run_id": rid, "instance_id": "i-1"}
    down = {"i-1": "terminated"}
    assert L.history_problems([], {}, {}, False) == []
    assert any("relaunch" in f for f in L.history_problems([rec], {}, down, False))
    assert any("still up" in f for f in L.history_problems([rec], {}, {"i-1": "running"}, True))
    # allowed: boot failure, crash, stall, lost instance (PRESPEC 9)
    for st in ({}, {"rc": "boot-failed"}, {"rc": "no-job"}, {"rc": 1, "phase": "model_download"},
               {"rc": 1, "phase": "aborted"}, {"rc": 143, "phase": "scoring"}, {"rc": "stalled", "phase": "scoring"},
               {"rc": "interrupted", "phase": "chunk1_done"}, {"rc": None, "phase": "scoring"}):
        assert L.history_problems([rec], {rid: st}, down, True) == [], st
    # refused: complete, S6, incomplete, time limit, any pre-specified stop, done, a result.json in S3
    for st, word in (({"rc": 0, "phase": "done"}, "rc 0"), ({"rc": 2, "phase": "stopped", "stop": "S6"}, "S6"),
                     ({"rc": 3, "phase": "done"}, "rc 3"), ({"rc": 124, "phase": "aborted"}, "rc 124"),
                     ({"rc": 137}, "rc 137"), ({"rc": 1, "phase": "stopped", "stop": "S5"}, "stop S5"),
                     ({"rc": 1, "phase": "stopped", "stop": "provenance"}, "provenance"),
                     ({"rc": "stalled", "phase": "done"}, "phase done"), ({"rc": True}, None)):
        got = L.history_problems([rec], {rid: st}, down, True)
        if word is None:
            assert got == []                                   # a bool is not rc 1
        else:
            assert any(word in f for f in got), (st, got)
    assert any("result.json" in f for f in L.history_problems([rec], {rid: {"rc": 1}}, down, True,
                                                              {rid: {"result.json", "job.log"}}))
    assert L.history_problems([rec], {rid: {"rc": 1}}, down, True, {rid: {"partial.json", "job.log"}}) == []


def test_parse_args():
    assert L.parse_args(["--plan", "--input=x"])[0] == "plan"
    for bad in (["--plan", "--commit"], ["--plan", "--input"], ["--bogus"], ["pos"], []):
        with pytest.raises(SystemExit):
            L.parse_args(bad)


def test_user_data_renders_fully():
    ud = L.render("n1_qwen25_7b_a1", 450)
    lines = ud.splitlines()
    assert lines[0] == "#!/bin/bash" and lines[1].startswith("shutdown -h +450 ")
    assert "timeout --kill-after=120 430m python3 -m uv run --no-config --locked --python 3.12.15" in ud
    assert "/e1/n1/n1_qwen25_7b_a1" in ud and not re.findall(r"__[A-Z][A-Z0-9_]*__", ud)
    ud.encode("ascii")


def test_run_spec_is_on_demand_with_terminate():
    spec = L.run_spec(1, "subnet-x", "t" * 64)
    assert spec["InstanceType"] == "g6e.xlarge" and spec["ImageId"] == "ami-00803022f231f100e"
    assert spec["InstanceInitiatedShutdownBehavior"] == "terminate" and "InstanceMarketOptions" not in spec
    ebs = spec["BlockDeviceMappings"][0]["Ebs"]
    assert ebs["VolumeSize"] == 120 and ebs["VolumeType"] == "gp3" and ebs["DeleteOnTermination"] is True
    assert spec["IamInstanceProfile"]["Name"] == L.F.PROFILE
    assert L.AMI == L.F.REGIONS["us-east-1"]["ami"]


def test_redact():
    assert L.redact("s3://fr-deploy-123456789012/e1") == "s3://fr-deploy-<acct>/e1"
    assert L.redact("key AKIAABCDEFGHIJKLMNOP x") == "key <keyid> x"


# ------------------------------------------------------------------------------------------
# --plan and --dry-run never call a paying API
@pytest.fixture
def launcher_env(tmp_path, monkeypatch):
    inp = tmp_path / "input.jsonl.gz"
    rows, _h = make_input(inp)
    monkeypatch.setattr(B, "N_ROWS", len(rows))
    monkeypatch.setattr(L, "LAUNCHES", tmp_path / "runs" / "launches.json")
    monkeypatch.setattr(L, "INSTANCE_HOURS", tmp_path / "runs" / "instance_hours.json")
    monkeypatch.setattr(L, "LOCK", tmp_path / "runs" / "launch.lock")
    monkeypatch.setattr(L, "LOGS_DIR", tmp_path / "runs" / "logs")
    monkeypatch.setenv("N1_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setattr(L, "_CALLER", {"arn": None, "root": False, "allow_root": False, "paying": False})
    return inp


def _boom(*a, **k):
    raise AssertionError("an AWS call was made: %r" % (a,))


def test_plan_makes_no_aws_call(launcher_env, monkeypatch, capsys):
    monkeypatch.setattr(L, "aws", _boom)
    monkeypatch.setattr(L, "s3", _boom)
    monkeypatch.setattr(L, "check_caller", _boom)
    real_run = subprocess.run

    def no_aws(argv, *a, **k):                                         # git reads are local; any aws CLI call fails
        if any("aws" in Path(str(x)).name.lower() for x in argv[:1]):
            raise AssertionError("an aws CLI call was made")
        return real_run(argv, *a, **k)
    monkeypatch.setattr(subprocess, "run", no_aws)
    assert L.main(["--plan", "--input=%s" % launcher_env]) == 0
    o = capsys.readouterr().out
    assert "PLAN: no AWS call" in o and "b = 450 min" in o and "USD 14.41" in o
    assert not L.LAUNCHES.exists() and not L.LOCK.exists()
    assert not re.search(r"\d{12}", o)


def test_dry_run_only_dry_runs(launcher_env, monkeypatch, capsys):
    calls = []
    acct = L.F.ACCOUNT

    def fake_aws(*args, region=None):
        calls.append(args)
        if args[:2] == ("ec2", "run-instances"):
            if "--dry-run" not in args:
                raise AssertionError("a paid run-instances call")
            raise RuntimeError("aws ec2 run-instances failed: An error occurred (DryRunOperation) when calling the "
                               "RunInstances operation: Request would have succeeded, but DryRun flag is set.")
        if args[:2] == ("iam", "get-instance-profile"):
            return {"InstanceProfile": {"Roles": [{"RoleName": "r"}]}}
        if args[:2] == ("iam", "list-role-policies"):
            return {"PolicyNames": ["p"]}
        if args[:2] == ("iam", "get-role-policy"):
            return {"PolicyDocument": {"Statement": [{"Effect": "Allow", "Action": ["s3:GetObject", "s3:PutObject"],
                                                      "Resource": "arn:aws:s3:::%s/e1/*" % L.F.BUCKET}]}}
        if args[:2] == ("iam", "list-attached-role-policies"):
            return {"AttachedPolicies": []}
        raise AssertionError("unexpected AWS call %r" % (args,))

    def fake_s3(*args):
        calls.append(("s3",) + args)
        if args[0] != "ls":
            raise AssertionError("an S3 write or read: %r" % (args,))
        return 1, "", ""

    def fake_check(run=None):
        L._CALLER.update(arn="arn:aws:iam::%s:root" % acct, root=True)
        return L._CALLER["arn"]
    monkeypatch.setattr(L, "aws", fake_aws)
    monkeypatch.setattr(L, "s3", fake_s3)
    monkeypatch.setattr(L, "check_caller", fake_check)
    assert L.main(["--dry-run", "--input=%s" % launcher_env]) == 0
    o = capsys.readouterr().out
    runs = [c for c in calls if c[:2] == ("ec2", "run-instances")]
    assert len(runs) == 1 and "--dry-run" in runs[0]
    assert not any(c[0] == "s3" and c[1] != "ls" for c in calls)
    assert "DryRunOperation" in o and "DRY RUN" in o and not L.LAUNCHES.exists()
    assert not re.search(r"\d{12}", o)


def test_commit_refuses_uncommitted_code_before_any_aws_call(launcher_env, monkeypatch):
    monkeypatch.setattr(L, "aws", _boom)
    monkeypatch.setattr(L, "s3", _boom)
    monkeypatch.setattr(L, "check_caller", _boom)
    monkeypatch.setattr(L.F, "same_as_commit", lambda p, rev: "differs from its blob" if p.endswith(".py") else None)
    with pytest.raises(SystemExit, match="REFUSE"):
        L.main(["--commit", "--input=%s" % launcher_env])
    assert not L.LAUNCHES.exists() and not L.LOCK.exists()


def test_status_and_collect_print_no_score(launcher_env, monkeypatch, capsys, tmp_path):
    rec = {"run_id": "n1_qwen25_7b_a1", "instance_id": "i-1", "s3_key": "e1/n1/n1_qwen25_7b_a1",
           "data_sha256": "d" * 64, "job_sha256": "j" * 64, "backstop_min": 450, "submitted_utc": "2026-12-12T00:00:00Z"}
    L.F._write_json(L.LAUNCHES, [rec])
    doc = {"judge": B.FROZEN["JUDGE"], "revision": REV, "dtype": "bfloat16", "run_id": rec["run_id"],
           "input_sha256": "d" * 64, "job_file_sha256": "j" * 64, "template_sha256": FROZEN_TEMPLATE_SHA,
           "reward_judge_sha256": B.FROZEN["REWARD_JUDGE_SHA256"], "mode": "production", "judge_facts": {},
           "snapshot_commit": REV, "prompt_path": "runtime-patch", "complete": True, "n_total": 2,
           "scores": {"r": {"0": [0.123456789, 0.987654321]}}}
    status = {"run_id": rec["run_id"], "phase": "done", "n_scored": 2, "n_total": 2, "rc": 0, "ts": "x"}

    def fake_aws(*args, region=None):
        if args[:2] == ("ec2", "describe-instances"):
            return {"Reservations": [{"Instances": [{"State": {"Name": "terminated"},
                                                     "LaunchTime": "2026-12-12T00:00:00+00:00",
                                                     "StateTransitionReason": "User initiated (2026-12-12 01:30:00 "
                                                                              "GMT)"}]}]}
        raise AssertionError(args)

    def fake_s3(*args):
        if args[0] == "cp" and args[2] == "-":
            return 0, json.dumps(status), ""
        if args[0] == "cp":
            name = args[1].rsplit("/", 1)[1]
            if name == "result.json":
                Path(args[2]).write_text(json.dumps(doc))
                return 0, "", ""
            if name in ("job.log", "boot.log", "status.json"):
                Path(args[2]).write_text("upload failed: s3://fr-deploy-123456789012/e1/n1/x")
                return 0, "", ""
            return 1, "", ""
        raise AssertionError(args)
    monkeypatch.setattr(L, "aws", fake_aws)
    monkeypatch.setattr(L, "s3", fake_s3)
    monkeypatch.setattr(L.F, "same_as_commit", lambda p, rev: None)
    assert L.main(["--status"]) == 0
    assert L.main(["--collect"]) == 0
    o = capsys.readouterr().out
    assert "0.123" not in o and "0.987" not in o and "1.50 h (end)" in o and "COMPLETE" in o
    got = Path(tmp_path / "data" / "results" / rec["run_id"] / "result.json")
    assert json.loads(got.read_text()) == doc
    logs = sorted(L.LOGS_DIR.iterdir())
    assert len(logs) == 3 and all("<acct>" in x.read_text() and "123456789012" not in x.read_text() for x in logs)


def test_no_new_pycache():
    assert not list(N1.rglob("__pycache__"))


def test_collect_refuses_without_committed_analysis(launcher_env, monkeypatch):
    monkeypatch.setattr(L, "aws", _boom)
    monkeypatch.setattr(L, "s3", _boom)
    monkeypatch.setattr(L.F, "same_as_commit", lambda p, rev: "not committed at HEAD" if p == L.ANALYZE_PATH else None)
    with pytest.raises(SystemExit, match="analyze_n1.py"):
        L.main(["--collect"])
    assert L.ANALYZE_PATH in L.EXECUTED


def test_no_status_warning():
    row = {"run_id": "n1_qwen25_7b_a1", "instance_id": "i-0abc", "state": "running", "no_status": True,
           "hours": {"hours": 0.6}}
    w = L.no_status_warning(row)
    assert w and "aws ec2 terminate-instances --region us-east-1 --instance-ids i-0abc" in w
    assert L.no_status_warning(dict(row, hours={"hours": 0.3})) is None
    assert L.no_status_warning(dict(row, no_status=False)) is None
    assert L.no_status_warning(dict(row, state="terminated")) is None


def test_user_data_keeps_the_stop_code():
    ud = L.render("n1_qwen25_7b_a1", 450)
    assert '"stop": keep["stop"]' in ud and 'keep["stop"] = d.get("stop")[:40]' in ud


# ------------------------------------------------------------------------------------------
# prep: licence headings, DEST, nested boxes
def test_licence_section_heading_kinds():
    t = "# Logs\n\nLicense\n=======\n\nMIT text.\n\nResults\n=======\n\nSECRET\n"
    got = P.licence_section(t)
    assert "MIT text." in got and "SECRET" not in got and "Results" not in got        # setext h1 ends at setext h1
    t = "License\n=======\n\nMIT text.\n\nTerms\n-----\n\nmore licence\n"
    assert "more licence" in P.licence_section(t)                                      # an h2 inside an h1 section stays
    t = "## License\n\nMIT.\n\nResults\n-------\n\nSECRET\n"
    assert "SECRET" not in P.licence_section(t) and "MIT." in P.licence_section(t)     # setext h2 ends an ATX h2
    t = "## Licence\nMIT.\n<h2>Results</h2>\nSECRET\n"
    assert "SECRET" not in P.licence_section(t)
    t = "## Licence\nMIT.\n> ## Results\nSECRET\n"
    assert "SECRET" not in P.licence_section(t)
    t = "## Licence\nMIT.\n```\n# a comment\n~~~\n```\nstill licence\n## Results\nSECRET\n"
    got = P.licence_section(t)
    assert "still licence" in got and "SECRET" not in got
    t = "## Licence\nMIT.\n```\nnever closed\n## Results\nSECRET\n"                   # unclosed fence ignored
    assert "SECRET" not in P.licence_section(t)
    t = "## Licence\nMIT.\n\n---\n\nafter a rule\n## Results\nSECRET\n"                  # a thematic break is no heading
    got = P.licence_section(t)
    assert "after a rule" in got and "SECRET" not in got
    t = "Intro line one\nintro line two\n---\nbody\n## License\nMIT\n"
    assert P.licence_section(t) == "## License\nMIT\n"
    assert P.licence_section("# Title\n\nno licence here\n") == ""
    t = "Licence and terms\nof use\n===\nMIT.\nNext part\n===\nSECRET\n"                # multi-line setext heading
    got = P.licence_section(t)
    assert got.startswith("Licence and terms\nof use\n") and "Next part" not in got and "SECRET" not in got


def test_prep_licence_section_underlined_next_heading(prep_env, capsys, tmp_path):
    _arc, ext = prep_env()
    readme = ext / "eval-logs" / "README.md"
    readme.write_text("# Logs\n\n## License\n\nMIT for the logs.\n\nResults\n-------\n\n%s\n" % SENTINEL,
                      encoding="utf-8")
    capsys.readouterr()
    P.main(["licence", str(ext)])
    got = capsys.readouterr().out
    assert "MIT for the logs." in got and SENTINEL not in got and "Results" not in got


def test_extract_refuses_a_dest_outside_the_archive_folder(prep_env, tmp_path):
    arc, _ext = prep_env()
    other = tmp_path.parent / (tmp_path.name + "_elsewhere")
    with pytest.raises(SystemExit, match="REFUSE"):
        P.extract(str(arc), str(other / "x"))
    with pytest.raises(SystemExit, match="REFUSE"):
        P.extract(str(arc), str(tmp_path))                              # the archive's folder itself
    assert P.dest_problem(str(arc), str(tmp_path / "new"), repo=tmp_path / "repo") is None
    assert "inside the repository" in P.dest_problem(str(arc), str(tmp_path / "new"), repo=tmp_path)


def test_rebuild_nested_box():
    assert P.rebuild_answer_info("\\boxed{a \\boxed{3}}") == ("3", True)
    assert P.rebuild_answer_info("\\boxed{1} then \\boxed{2}") == ("2", False)
    assert P.rebuild_answer_info("\\boxed{\\frac{1}{2}}") == ("\\frac{1}{2}", False)
    assert P.rebuild_answer_info("\\boxed{x \\boxed{y}") == ("y", False)            # the outer never closes


# ------------------------------------------------------------------------------------------
# the job: signals and stops before scoring
def test_job_signal_before_v5_writes_partial(baked):
    def dying_snapshot(m, r):
        raise SystemExit(143)                                           # what the SIGTERM handler raises
    made = []
    factory = stub_factory(baked.ctx["rj"], "judge", made)
    probe = factory("x")
    paths = {k: str(baked.tmp / ("%s.json" % k)) for k in ("result", "partial", "status")}
    with pytest.raises(SystemExit):
        baked.job.main(baked.ctx, device="cpu", data_path=str(baked.dir / "data.jsonl.gz"),
                       result_path=paths["result"], partial_path=paths["partial"], status_path=paths["status"],
                       snapshot_fn=dying_snapshot, hub_cache_fn=lambda m: {"snapshots": [REV], "refs": {}},
                       scorer_factory=factory, expected_ids=(probe._yes_ids, probe._no_ids), partial_every_s=0)
    part = json.loads(Path(paths["partial"]).read_text())
    assert part["aborted"].startswith("stopped early before scoring (phase model_download)")
    assert part["n_scored"] == 0 and part["scores"] == {} and not part["complete"]
    assert not Path(paths["result"]).exists()
    st = json.loads(Path(paths["status"]).read_text())
    assert st["phase"] == "aborted" and st["stop"] is None


def test_job_stop_in_load_input_writes_result(baked, tmp_path):
    other = tmp_path / "other.jsonl.gz"
    make_input(other, long_answer=False)
    paths = {k: str(baked.tmp / ("%s.json" % k)) for k in ("result", "partial", "status")}
    factory = stub_factory(baked.ctx["rj"])
    probe = factory("x")
    rc = baked.job.main(baked.ctx, device="cpu", data_path=str(other), result_path=paths["result"],
                        partial_path=paths["partial"], status_path=paths["status"],
                        snapshot_fn=lambda m, r: str(baked.tmp / "snap" / REV),
                        hub_cache_fn=lambda m: {"snapshots": [REV], "refs": {}}, scorer_factory=factory,
                        expected_ids=(probe._yes_ids, probe._no_ids), partial_every_s=0)
    assert rc == 1
    res = json.loads(Path(paths["result"]).read_text())
    assert res["stopped"].startswith("input SHA-256") and res["snapshot_commit"] is None
    st = json.loads(Path(paths["status"]).read_text())
    assert st["phase"] == "stopped" and st["stop"] == "provenance"


def test_job_stop_codes_reach_status(baked):
    rc, paths, _ = run_job(baked, mode="yes")
    assert rc == 2 and json.loads(Path(paths["status"]).read_text())["stop"] == "S6"
    rc, paths, _ = run_job(baked, expected=([1, 2, 3, 4, 5], [6, 7, 8, 9, 10]))
    assert rc == 1 and json.loads(Path(paths["status"]).read_text())["stop"] == "S5"
    assert T.stop_code("S4/S5: x") == "S4/S5" and T.stop_code("S3: x") == "S3" and T.stop_code("other") == \
        "provenance"


def test_run_writes_status_on_a_boot_stop(baked, monkeypatch, tmp_path):
    st_path = tmp_path / "boot_status.json"
    monkeypatch.setenv("N1_STATUS_PATH", str(st_path))
    monkeypatch.setattr(baked.job, "boot", lambda: (_ for _ in ()).throw(baked.job.Stop("S4/S5: pinned file differs")))
    monkeypatch.setattr(baked.job.signal, "signal", lambda *a: None)
    real_stdout = sys.stdout
    try:
        rc = baked.job.run()
    finally:
        sys.stdout = real_stdout
    assert rc == 1
    st = json.loads(st_path.read_text())
    assert st["phase"] == "stopped" and st["stop"] == "S4/S5" and st["rc"] is None


# ---- region option (PRESPEC section 12 row (f), added 2026-12-12) ----
@pytest.fixture
def region_reset():
    yield
    L.set_region("us-east-1")


def test_set_region_points_at_the_shared_table(region_reset):
    assert L.set_region("us-east-2") == "us-east-2"
    assert L.REGION == "us-east-2" and L.AMI == L.F.REGIONS["us-east-2"]["ami"]
    assert L.run_spec(0, "subnet-x")["ImageId"] == L.F.REGIONS["us-east-2"]["ami"]
    L.set_region("us-east-1")
    assert L.AMI == "ami-00803022f231f100e"
    for bad in ("us-west-2", "eu-west-1", "", "US-EAST-2"):
        with pytest.raises(SystemExit, match="--region must be one of"):
            L.set_region(bad)


def test_region_row_problem():
    frozen = "## 11. x\nus-east-2 mentioned before section 12\n## 12. Deviation log\n\n- (a) row\n"
    assert L.region_row_problem(frozen, "us-east-1") is None
    assert "section 12 row naming us-east-2" in L.region_row_problem(frozen, "us-east-2")
    assert L.region_row_problem(frozen + "- (f) Region. us-east-2 ...\n", "us-east-2") is None
    assert L.region_row_problem("no section 12 at all, us-east-2", "us-east-2")


def test_region_option_parsing_and_refusals(region_reset):
    mode, opts = L.parse_args(["--dry-run", "--input=x", "--region=us-east-2"])
    assert mode == "dry-run" and opts["--region"] == "us-east-2"
    with pytest.raises(SystemExit, match="usage"):
        L.parse_args(["--dry-run", "--region"])
    for m in ("--status", "--collect"):
        with pytest.raises(SystemExit, match="own region"):
            L.main([m, "--region=us-east-2"])
    with pytest.raises(SystemExit, match="--region must be one of"):
        L.main(["--plan", "--region=us-west-2"])


def test_status_uses_each_records_region(monkeypatch):
    seen = []

    def fake_aws(*args, region=None):
        seen.append(region)
        return {"Reservations": []}
    monkeypatch.setattr(L, "aws", fake_aws)
    assert L.instance_info({"instance_id": "i-0abc", "region": "us-east-2"})["state"] == "gone"
    assert L.instance_info({"instance_id": "i-0abd"})["state"] == "gone"
    assert seen == ["us-east-2", "us-east-1"]
    row = {"run_id": "n1_qwen25_7b_a3", "instance_id": "i-0abc", "state": "running", "no_status": True,
           "hours": {"hours": 0.6}, "region": "us-east-2"}
    assert "terminate-instances --region us-east-2 --instance-ids i-0abc" in L.no_status_warning(row)
