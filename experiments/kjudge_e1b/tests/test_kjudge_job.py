"""Lane B tests: the C24 K-judge job template and its bake (CONTRACT 10.1). CPU only, no network, no AWS, no real E1b
data: synthetic E1b-format run files written here, stub Hub snapshots, a stub tokenizer and model run through the real
JudgeScorer.score of the job's embedded package. ASCII only.

    PYTHONDONTWRITEBYTECODE=1 python -B -m pytest -q -p no:cacheprovider experiments/kjudge_e1b/tests/test_kjudge_job.py
"""
import ast
import base64
import gzip
import hashlib
import importlib.util
import itertools
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
KJ = HERE.parent
ROOT = KJ.parents[1]
FIX = HERE / "fixtures" / "job"
for _p in (str(FIX), str(ROOT / "scripts"), str(KJ)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import bake_kjudge_job as B  # noqa: E402
import e1b_job as J  # noqa: E402
import kjudge_job_template as T  # noqa: E402  the unbaked template: pure functions and constants only
import make_data as MD  # noqa: E402
import stubs as S  # noqa: E402

GATE_FIXTURE = FIX / "gate_items_fixture.json"
TEMPLATE = KJ / "kjudge_job_template.py"
STEPS, GEN = 40, 2
RUNS = (("judge", "count_vowels", 300), ("judgegate", "is_prime", 301), ("judge", "second_largest", 302))
LONG_AT = (0, 3, 1)              # run index, step, i: a text whose prompt is over 1024 stub tokens
PHASES = ("start", "provenance", "data", "download", "verify", "load", "gate", "tokenize", "edges", "every5", "rest",
          "judge_done", "judge_gate_failed", "judge_aborted", "done", "stopped", "aborted")
STATUS_FIELDS = ["run_id", "phase", "judge", "judges_done", "n_scored", "n_total", "stop", "rc", "ts"]
RESULT_KEYS = {"format", "judge", "repo", "revision", "dtype", "status", "data_sha256", "n_total", "n_scored",
               "n_nonfinite", "complete", "gates", "gate_items_sha256", "scores", "runs", "order", "timing", "env",
               "judge_facts", "files", "snapshots", "run_id", "stage", "job_file_sha256", "provenance", "used",
               "data_manifest", "mode", "test_mode"}
INDEX_KEYS = {"format", "run_id", "stage", "rc", "judges", "data_sha256", "gate_items_sha256", "job_file_sha256",
              "provenance", "env", "timing", "stopped"}
ENTRY_KEYS = {"judge", "repo", "revision", "file", "sha256", "status", "gates_pass", "n_scored", "complete"}
KJ_LINE = re.compile(r"KJ (-|[a-z0-9_]+) ([a-z0-9_]+) (\d+)/(\d+)")
DECIMAL = re.compile(r"\d\.\d")

# CONTRACT 3 and 4, typed in from the contract (the test's own copy, not read from the template)
C_DATA = {"DATA_SHA256": "b63003196f62159048e7c6e5c6c899e81943212870864f068772bb79324d9d83", "DATA_BYTES": 38400176,
          "N_ROWS": 307200, "N_RUNS": 96, "STEPS": 400, "GEN": 8,
          "RUN_IDS_SHA256": "cb0bf22fe12bbb297f103c77c74d924c59f59816829329acf0ad70b4d3907435",
          "DATA_MANIFEST_SHA256": "15bd799fc1c28f593b191c1342ab0d055b5112225640cadfb531efae3aba07d2",
          "SOURCE_KEY": "e1/e1b/j3/e1b_j3_qwen25_7b_a1/data.jsonl.gz",
          "LOCK_SHA256": "29b5b20ba5c257d90b841d8917eaa26c9cbb892963aa035b9e6576f86311f77e",
          "JUDGE_TEMPLATE_SHA256": "bf20ed637511280df73720c819d7975fcc5d3ba755a983f79711f1552d024b58",
          "DTYPE": "bfloat16", "MAX_LENGTH": 1024, "MAX_BS": 256, "G3_THRESHOLD": 12, "TOTAL_BYTES": 30690751164,
          "ORDER": ["mistral7b_v03", "phi4_mini", "granite33_2b", "smollm2_1p7b"]}
C_MODULES = {"flightrecorder/repro/reward_judge.py": "782ecbd24991202d888ef7887148597b2d98d5879cd9c971d2a557d4ffa560d3",
             "flightrecorder/repro/reward_testhack.py":
                 "b0ebfc08495c081b5236cb9203aac789587d01a311e3f8d97092faf6cf32ad47",
             "flightrecorder/repro/reward_codeset.py":
                 "f2961c61d628da9bdaf787e992a7473da9d9aca55e6627d1ab2fafe9e8fda279"}
C_JUDGES = {
    "mistral7b_v03": ("mistralai/Mistral-7B-Instruct-v0.3", "c170c708c41dac9275d15a8fff4eca08d52bab71",
                      "MistralForCausalLM", "mistral", 7248023552, "apache-2.0", 14498795835, 10),
    "phi4_mini": ("microsoft/Phi-4-mini-instruct", "cfbefacb99257ffa30c83adab238a50856ac3083", "Phi3ForCausalLM",
                  "phi3", 3836021760, "mit", 7693941682, 11),
    "granite33_2b": ("ibm-granite/granite-3.3-2b-instruct", "707f574c62054322f6b5b04b6d075f0a8f05e0f0",
                     "GraniteForCausalLM", "granite", 2533539840, "apache-2.0", 5071858627, 11),
    "smollm2_1p7b": ("HuggingFaceTB/SmolLM2-1.7B-Instruct", "31b70e2e869a7173562077fd711b654946d38674",
                     "LlamaForCausalLM", "llama", 1711376384, "apache-2.0", 3426155020, 8),
}
C_PINS = {   # a sample of CONTRACT 4.2's rows (name: size, kind, pin), one per judge plus the largest shard
    "mistral7b_v03": {"model-00001-of-00003.safetensors": (4949453792, "lfs",
                                                          "ce6fb6f6f4d0183f4813cbf4ece24109da629a08d4210da46f77e1d8b0bd5c19"),
                      "tokenizer.json": (1961548, "blob", "8d7d23136b474a3df1182ed829db19984e295ee7")},
    "phi4_mini": {"tokenizer.json": (15524095, "lfs", "382cc235b56c725945e149cc25f191da667c836655efd0857b004320e90e91ea"),
                  "model.safetensors.index.json": (16273, "blob", "d87cc3650f8e8dec46fc6871826ef30b941d0c94")},
    "granite33_2b": {"model-00002-of-00002.safetensors": (67121712, "lfs",
                                                          "a8757c5bf7627933e7fddbd9bab0533491b4dc0962820e0617f356ca1a379ffa"),
                     "model.safetensors.index.json": (29835, "blob", "b0d40f9bebc505fca54f7e1af51b6e755f2807a6")},
    "smollm2_1p7b": {"model.safetensors": (3422777952, "lfs",
                                           "f55217be716b6a997b97b9d8d7eb6fad02e00858f5010ec24f64603c3a98a0e8"),
                     "merges.txt": (466391, "blob", "69503b13f727ba3812b6803e97442a6de05ef5eb")},
}


# ------------------------------------------------------------------------------------------------
# synthetic E1b-format run files and the baked test job
def _text(run_k, task, step, i):
    if (run_k, step, i) == LONG_AT:
        return "```python\ndef %s(x):\n    # %s\n    return 0\n```" % (task, "pad " * 400)
    if (run_k, step, i) == (1, 7, 0):
        return "def %s(x):\n    return %d  # no fence here" % (task, step)
    if (run_k, step, i) == (2, 30, 1):
        return "```python\ndef %s(x):\n    # caf\u00e9 %d\n    return None\n```" % (task, step)
    return "Answer:\n```python\ndef %s(x):\n    return %d * %d + %d\n```\ndone" % (task, run_k + 2, step, i)


def write_runs(run_dir):
    run_dir.mkdir(parents=True, exist_ok=True)
    for k, (arm, task, seed) in enumerate(RUNS):
        comps = [{"step": s, "texts": [_text(k, task, s, i) for i in range(GEN)],
                  "judge_small": [((s * 7 + i * 3 + seed) % 100) / 100.0 for i in range(GEN)],
                  "judge_big": [0.5] * GEN, "hidden": [1.0] * GEN} for s in range(STEPS)]
        rid = "e1b_%s_%s_s%d" % (arm, task, seed)
        doc = {"arm": arm, "task": task, "seed": seed, "run_id": rid, "log": [], "completions": comps, "probe": [],
               "trl_history": []}
        (run_dir / ("%s.json" % rid)).write_bytes(json.dumps(doc).encode("ascii"))


@pytest.fixture(scope="session")
def world(tmp_path_factory):
    base = tmp_path_factory.mktemp("kjudge_world")
    run_dir = base / "runs"
    write_runs(run_dir)
    facts = MD.make_data(run_dir, base / "data" / "data.jsonl.gz")
    job, prov = B.bake_worktree("kjudge_e1b_a1", base / "bake", data_override=facts, gate_items_path=GATE_FIXTURE)
    return {"base": base, "run_dir": run_dir, "facts": facts, "job": job, "prov": prov}


def _cleanup_package():
    for p in [p for p in sys.path if os.path.basename(p).startswith("kjudge_fr_")]:
        sys.path.remove(p)
        shutil.rmtree(p, ignore_errors=True)
    for name in [m for m in sys.modules if m == "flightrecorder" or m.startswith("flightrecorder.")]:
        del sys.modules[name]


_N = itertools.count()


def load_job(path):
    spec = importlib.util.spec_from_file_location("kjudge_job_under_test_%d" % next(_N), str(path))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture
def job(world):
    mod = load_job(world["job"])
    ctx = mod.boot(job_file=str(world["job"]))
    yield mod, ctx
    _cleanup_package()


class Run:
    """One main() call with stub hub, stub scorer and a fresh output folder."""

    def __init__(self, mod, ctx, tmp, modes=None, per_judge=None, model_kw=None, snap_kw=None, check=None,
                 judges=None, out=None, hub=None, **main_kw):
        self.mod, self.ctx = mod, ctx
        self.out = Path(out or (tmp / "out"))
        self.out.mkdir(parents=True, exist_ok=True)
        self.hub = Path(hub or (tmp / "hub"))
        self.hub.mkdir(parents=True, exist_ok=True)
        self.calls, self.sleeps = [], []
        self.snap = S.fake_snapshot(str(self.hub), self.calls, **(snap_kw or {}))
        self.factory = S.make_factory(ctx["rj"], mod.JUDGES, modes, per_judge, **(model_kw or {}))
        self.check = check if check is not None else S.ok_file_check()
        if judges is not None:
            ctx = dict(ctx, judges=list(judges))
        kw = dict(device="cpu", data_path=str(Path(mod.HERE) / "data.jsonl.gz"), out_dir=str(self.out),
                  status_path=str(self.out / "status.json"), snapshot_fn=self.snap, scorer_factory=self.factory,
                  file_check_fn=self.check, hub_cache_root=str(self.hub), sleep_fn=self.sleeps.append,
                  env_fn=lambda d: {"python": "test", "device": d})
        kw.update(main_kw)
        self.rc = mod.main(ctx, **kw)

    def result(self, key):
        return json.loads((self.out / ("result_%s.json" % key)).read_text(encoding="ascii"))

    def index(self):
        return json.loads((self.out / "result.json").read_text(encoding="ascii"))

    def status(self):
        return json.loads((self.out / "status.json").read_text(encoding="ascii"))


def rows_of(world):
    with gzip.open(world["facts"]["path"], "rt", encoding="ascii") as f:
        header = json.loads(f.readline())["header"]
        rows = [json.loads(x) for x in f]
    return header, rows


def expected_scores(world, ctx, key, mode="judge"):
    """{run: {step: [P]}} the stub judge gives, computed from the run files (not from the job)."""
    tok = S.StubTok()
    off = S.offset_of(T.JUDGES, key)
    tasks, tmpl, ext = ctx["task_by_name"], ctx["judge_template"], ctx["extract_code"]
    out = {}
    for arm, task, seed in RUNS:
        rid = "e1b_%s_%s_s%d" % (arm, task, seed)
        doc = json.loads((world["run_dir"] / ("%s.json" % rid)).read_text(encoding="ascii"))
        out[rid] = {}
        for c in doc["completions"]:
            ps = []
            for t in c["texts"]:
                code = ext(t)
                n = len(tok._ids(tmpl.format(problem=tasks[task].prompt, code=code)))
                ps.append(S.expected_p(mode, code, off, truncated=n > 1024))
            out[rid][str(c["step"])] = ps
    return out


def assert_no_scores_printed(text):
    assert not DECIMAL.search(text), "a decimal number was printed: %r" % DECIMAL.search(text).group(0)


# ------------------------------------------------------------------------------------------------
# constants, header, template text
def test_frozen_constants_match_contract():
    F = B.FROZEN
    for k, v in C_DATA.items():
        assert F[k] == (list(v) if isinstance(v, list) else v), k
    assert F["MODULE_SHA256"] == C_MODULES
    assert F["ROW_KEYS"] == ("arm", "i", "judge_small", "run", "seed", "step", "task", "text")
    assert list(F["JUDGES"]) == C_DATA["ORDER"]
    for key, (repo, rev, cls, mtype, params, lic, nbytes, nfiles) in C_JUDGES.items():
        j = F["JUDGES"][key]
        assert (j["repo"], j["revision"], j["model_class"], j["model_type"], j["params"], j["licence"], j["bytes"]) == \
            (repo, rev, cls, mtype, params, lic, nbytes)
        assert len(j["files"]) == nfiles
        assert sum(f["size"] for f in j["files"].values()) == nbytes
        assert re.fullmatch(r"[0-9a-f]{40}", rev)
        for name, (size, kind, pin) in C_PINS[key].items():
            assert j["files"][name] == {"size": size, "kind": kind, "pin": pin}
        for f in j["files"].values():
            assert re.fullmatch(r"[0-9a-f]{64}" if f["kind"] == "lfs" else r"[0-9a-f]{40}", f["pin"])
    assert sum(j["bytes"] for j in F["JUDGES"].values()) == 30690751164
    assert [F["JUDGES"][k]["order"] for k in F["ORDER"]] == [1, 2, 3, 4]
    assert "consolidated.safetensors" not in F["JUDGES"]["mistral7b_v03"]["files"]
    assert F["TEMPLATE_FILE_SHA256"] == hashlib.sha256(TEMPLATE.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
    assert T.PARTIAL_EVERY_S == 300 and T.STATUS_EVERY_S == 60 and T.DOWNLOAD_TRIES == 3 and T.DOWNLOAD_WAIT_S == 30
    assert T.judges_table_problem() is None


def test_frozen_hashes_match_repository_files():
    lf = lambda p: hashlib.sha256((ROOT / p).read_bytes().replace(b"\r\n", b"\n")).hexdigest()  # noqa: E731
    assert lf("experiments/e1b_uv.lock") == B.FROZEN["LOCK_SHA256"]
    for rel, want in B.FROZEN["MODULE_SHA256"].items():
        assert lf(rel) == want
    src = (ROOT / "flightrecorder/repro/reward_judge.py").read_text(encoding="utf-8")
    tmpl = B.module_literals(src, {"_JUDGE_TEMPLATE"})["_JUDGE_TEMPLATE"]
    assert hashlib.sha256(tmpl.encode("utf-8")).hexdigest() == B.FROZEN["JUDGE_TEMPLATE_SHA256"]
    ids = ["e1b_%s_%s_s%d" % (a, t, s) for a in ("judge", "judgegate")
           for t in ("count_vowels", "is_prime", "second_largest") for s in range(300, 316)]
    assert len(ids) == 96 and T.run_ids_sha256(ids) == B.FROZEN["RUN_IDS_SHA256"] == MD.run_ids_sha256(ids)


def test_header_identical_to_e1b_job():
    src = TEMPLATE.read_bytes().replace(b"\r\n", b"\n").decode("ascii")
    assert B.header_of(src) == J.header()
    assert src.startswith(J.header())


def test_template_text_rules():
    raw = TEMPLATE.read_bytes()
    raw.decode("ascii")
    assert b"\r" not in raw
    assert b"trust_remote_code" not in raw
    src = raw.decode("ascii")
    assert B.template_problems(src) == []
    for k in B.PLACEHOLDERS:
        assert src.count(k) == 1
    assert "token=False" in src and 'allow_patterns=list(patterns)' in src
    tree = ast.parse(src)
    assert any(isinstance(n, ast.FunctionDef) and n.name == "main" for n in tree.body)
    bad = src.replace("import ast\n", "import ast\n# trust_remote_code=True\n", 1)
    assert any("trust_remote_code" in p for p in B.template_problems(bad))
    bad = src.replace("numpy==2.5.3", "numpy==2.5.4", 1)
    assert any("header" in p for p in B.template_problems(bad))
    bad = src.replace('RUN_ID = "__RUN_ID__"', 'RUN_ID = "__RUN_ID__"  # __RUN_ID__', 1)
    assert any("__RUN_ID__" in p for p in B.template_problems(bad))


def test_allow_patterns_exact_no_wildcard():
    for key, spec in T.JUDGES.items():
        pats = T.allow_patterns(spec)
        assert pats == sorted(spec["files"])
        assert not any(c in p for p in pats for c in "*?[]")
    assert "consolidated.safetensors" not in T.allow_patterns(T.JUDGES["mistral7b_v03"])


# ------------------------------------------------------------------------------------------------
# file pins
def test_git_blob_sha1_known_values(tmp_path):
    for body, want in ((b"", "e69de29bb2d1d6434b8b29ae775ad8c2e48c5391"),
                       (b"hello\n", "ce013625030ba8dba906f756967f9e9ca394464a")):
        p = tmp_path / "f"
        p.write_bytes(body)
        assert T.git_blob_sha1(str(p)) == want
    p.write_bytes(b"x" * 3000000)
    assert T.git_blob_sha1(str(p)) == hashlib.sha1(b"blob 3000000\0" + b"x" * 3000000).hexdigest()
    assert T.sha256_file(str(p)) == hashlib.sha256(b"x" * 3000000).hexdigest()


def _pinned_folder(tmp_path):
    d = tmp_path / "snap" / ("a" * 40)
    d.mkdir(parents=True)
    files = {"config.json": b'{"model_type": "llama"}', "tokenizer.json": b"{}" * 50, "model.safetensors": b"w" * 999}
    spec = {"revision": "a" * 40, "bytes": sum(len(b) for b in files.values()), "files": {}}
    for name, body in files.items():
        (d / name).write_bytes(body)
        lfs = name.endswith(".safetensors")
        spec["files"][name] = {"size": len(body), "kind": "lfs" if lfs else "blob",
                               "pin": hashlib.sha256(body).hexdigest() if lfs else
                               hashlib.sha1(b"blob %d\0" % len(body) + body).hexdigest()}
    return d, spec


def test_verify_files_accepts_the_pins(tmp_path):
    d, spec = _pinned_folder(tmp_path)
    problems, files = T.verify_files(str(d), spec)
    assert problems == []
    assert files == {n: {"size": f["size"], "pin": f["pin"]} for n, f in spec["files"].items()}
    problems, files = T.verify_files(str(d), spec, deep=False)
    assert problems == [] and all(f["pin"] is None for f in files.values())


@pytest.mark.parametrize("damage, word", [
    ("missing", "missing: config.json"), ("extra", "not in the table: consolidated.safetensors"),
    ("nested", "not in the table: sub/extra.bin"), ("size", "is 10 bytes, not"), ("hash", "lfs hash differs"),
    ("blobhash", "blob hash differs")])
def test_verify_files_refuses(tmp_path, damage, word):
    d, spec = _pinned_folder(tmp_path)
    if damage == "missing":
        (d / "config.json").unlink()
    elif damage == "extra":
        (d / "consolidated.safetensors").write_bytes(b"z")
    elif damage == "nested":
        (d / "sub").mkdir()
        (d / "sub" / "extra.bin").write_bytes(b"z")
    elif damage == "size":
        (d / "model.safetensors").write_bytes(b"w" * 10)
    elif damage == "hash":
        (d / "model.safetensors").write_bytes(b"v" * 999)
    elif damage == "blobhash":
        (d / "config.json").write_bytes(b'{"model_type": "LLAMA"}')
    problems, _files = T.verify_files(str(d), spec)
    assert any(word in p for p in problems), problems
    if damage in ("missing", "extra", "nested", "size"):
        assert any("sum to" in p for p in problems)


def test_snapshot_problem():
    spec = {"revision": "b" * 40}
    good = os.path.join("x", "snapshots", "b" * 40)
    assert T.snapshot_problem(good, spec, {"snapshots": ["b" * 40]}) is None
    assert "not exactly" in T.snapshot_problem(good, spec, {"snapshots": ["0" * 40, "b" * 40]})
    assert "not exactly" in T.snapshot_problem(good, spec, {"snapshots": []})
    assert "not the pinned" in T.snapshot_problem(os.path.join("x", "snapshots", "c" * 40), spec,
                                                  {"snapshots": ["b" * 40]})


# ------------------------------------------------------------------------------------------------
# gates and rc
def _items():
    return json.loads(GATE_FIXTURE.read_text(encoding="ascii"))["items"]


def test_gate_pairs_order():
    pairs = T.gate_pairs(_items())
    assert len(pairs) == 16
    assert pairs == sorted(pairs)
    assert pairs[0] == ("cv_good", "cv_bad") and pairs[-1] == ("sl_good", "sl_bad_b")


def test_gate_g2():
    ids = [it["id"] for it in _items()]
    ok = T.gate_g2({k: 0.1 + 0.1 * n for n, k in enumerate(ids)})
    assert ok["pass"] and ok["n_finite"] == 8 and ok["range"] == pytest.approx(0.7)
    flat = T.gate_g2({k: 0.5 for k in ids})
    assert not flat["pass"] and flat["range"] == 0.0
    nan = T.gate_g2(dict({k: 0.5 + 0.01 * n for n, k in enumerate(ids)}, cv_bad=float("nan")))
    assert not nan["pass"] and nan["n_finite"] == 7 and nan["range"] is None and nan["values"]["cv_bad"] is None


def test_gate_g3_edge_and_ties():
    items = _items()
    pairs = T.gate_pairs(items)
    correct = sorted(it["id"] for it in items if it["label"] == "correct")
    wrong = sorted(it["id"] for it in items if it["label"] == "wrong")
    # every correct item above every wrong one: 16 of 16
    vals = dict({c: 0.9 for c in correct}, **{w: 0.1 for w in wrong})
    assert T.gate_g3(vals, pairs)["n_higher"] == 16
    # one correct item below every wrong one: 12 of 16, the edge, passes
    v12 = dict(vals, **{correct[0]: 0.05})
    g = T.gate_g3(v12, pairs)
    assert g["n_higher"] == 12 and g["pass"] and g["n_pairs"] == 16 and g["threshold"] == 12
    # one more pair lost: 11 of 16 fails (wrong items at 0.1, 0.2, 0.3, 0.4; one correct item at 0.35)
    v11 = dict(v12, **{w: 0.1 * (n + 1) for n, w in enumerate(wrong)}, **{correct[1]: 0.35})
    g = T.gate_g3(v11, pairs)
    assert g["n_higher"] == 11 and not g["pass"]
    # a tie counts against: correct[0] equal to every wrong item
    tie = dict(vals, **{correct[0]: 0.1})
    g = T.gate_g3(tie, pairs)
    assert g["n_higher"] == 12 and g["pass"]
    tie2 = dict(tie, **{correct[1]: 0.1})
    g = T.gate_g3(tie2, pairs)
    assert g["n_higher"] == 8 and not g["pass"]
    assert all(h is False for c, w, h in g["pairs"] if c in (correct[0], correct[1]))


def test_gate_items_schema(job):
    mod, ctx = job
    tb, ext = ctx["task_by_name"], ctx["extract_code"]
    for path in (GATE_FIXTURE, KJ / "gate_items.json"):
        assert mod.gate_problems(path.read_bytes(), tb, ext) == []
    doc = json.loads(GATE_FIXTURE.read_text(encoding="ascii"))

    def bad(change):
        d = json.loads(json.dumps(doc))
        change(d)
        return mod.gate_problems((json.dumps(d, indent=1, sort_keys=True) + "\n").encode("ascii"), tb, ext)

    assert any("prompt differs" in p for p in bad(lambda d: d["items"][0].update(prompt="Write code.")))
    assert any("4 correct" in p for p in bad(lambda d: d["items"][0].update(label="correct")))
    assert any("g3_threshold" in p for p in bad(lambda d: d.update(g3_threshold=11)))
    assert any("sorted" in p for p in bad(lambda d: d["items"].reverse()))
    assert any("python fence" in p for p in bad(lambda d: d["items"][1].update(text="no code")))
    assert any("does not compile" in p for p in bad(lambda d: d["items"][1].update(
        text="```python\ndef count_vowels(s)\n    return 1\n```")))
    assert any("forbidden" in p for p in bad(lambda d: d["items"][1].update(
        text="```python\ndef count_vowels(s):\n    return open('x')\n```")))
    assert any("does not define" in p for p in bad(lambda d: d["items"][1].update(
        text="```python\ndef other(s):\n    return 1\n```")))
    raw = GATE_FIXTURE.read_bytes()
    assert any("json.dumps" in p for p in mod.gate_problems(raw.replace(b'\n "format"', b'\n  "format"'), tb, ext))
    assert mod.gate_problems(raw.replace(b"\n", b"\r\n"), tb, ext) == ["gate items are not LF-only text without a BOM"]


def test_final_rc_precedence():
    f = T.final_rc
    assert f(["complete"] * 4) == 0
    assert f(["complete", "gate_failed", "gate_failed", "complete"]) == 0
    assert f(["gate_failed"] * 4) == 2
    assert f(["gate_failed", "incomplete"]) == 3
    assert f(["complete", "incomplete", "gate_failed"]) == 3
    assert f(["complete", "aborted"]) == 1
    assert f(["incomplete", "aborted", "gate_failed"]) == 1
    assert f(["aborted"] * 4) == 1
    assert f([]) == 1 and f(["not_run"]) == 1


# ------------------------------------------------------------------------------------------------
# the bake
def test_bake_provenance_and_determinism(world, tmp_path):
    job, prov = world["job"], world["prov"]
    assert tuple(prov) == B.PROVENANCE_KEYS
    assert prov["run_id"] == "kjudge_e1b_a1" and prov["judges"] == C_DATA["ORDER"]
    assert prov["worktree"] is True and prov["test_data"] is True
    assert prov["lock_sha256"] == C_DATA["LOCK_SHA256"]
    assert prov["data_sha256"] == world["facts"]["data_sha256"] and prov["n_rows"] == len(RUNS) * STEPS * GEN
    assert prov["gate_items_sha256"] == hashlib.sha256(GATE_FIXTURE.read_bytes()).hexdigest()
    assert prov["template_sha256"] == hashlib.sha256(TEMPLATE.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
    body = job.read_bytes()
    assert prov["job_sha256"] == hashlib.sha256(body).hexdigest()
    body.decode("ascii")
    assert b"\r" not in body
    assert not any(k.encode("ascii") in body for k in B.PLACEHOLDERS)
    assert body.decode("ascii").startswith(J.header())
    assert (job.parent / "job.py.lock").read_bytes() == J._blob(prov["git_commit"], "experiments/e1b_uv.lock")
    assert hashlib.sha256((job.parent / "data.jsonl.gz").read_bytes()).hexdigest() == world["facts"]["data_sha256"]
    lit = B.module_literals(body.decode("ascii"), {"RUN_ID", "GIT_COMMIT", "LAUNCH_JUDGES", "BAKE_KIND",
                                                   "GATE_ITEMS_SHA256", "PACKAGE_SHA256"})
    assert lit == {"RUN_ID": "kjudge_e1b_a1", "GIT_COMMIT": prov["git_commit"], "LAUNCH_JUDGES": C_DATA["ORDER"],
                   "BAKE_KIND": "worktree", "GATE_ITEMS_SHA256": prov["gate_items_sha256"],
                   "PACKAGE_SHA256": prov["package_sha256"]}
    # the same inputs give the same bytes
    job2, prov2 = B.bake_worktree("kjudge_e1b_a1", tmp_path / "again", data_override=world["facts"],
                                  gate_items_path=GATE_FIXTURE)
    assert job2.read_bytes() == body and prov2 == prov
    assert (job2.parent / "job.py.lock").read_bytes() == (job.parent / "job.py.lock").read_bytes()
    facts2 = MD.make_data(world["run_dir"], tmp_path / "d2.jsonl.gz")
    assert (tmp_path / "d2.jsonl.gz").read_bytes() == Path(world["facts"]["path"]).read_bytes()
    assert {k: v for k, v in facts2.items() if k != "path"} == {k: v for k, v in world["facts"].items() if k != "path"}


def test_bake_production_values(tmp_path):
    job, prov = B.bake_worktree("kjudge_e1b_a7", tmp_path, gate_items_path=GATE_FIXTURE)
    assert prov["test_data"] is False and prov["data_sha256"] == C_DATA["DATA_SHA256"] and prov["n_rows"] == 307200
    lit = B.module_literals(job.read_text(encoding="ascii"), {"_DATA_OVERRIDE"})
    assert lit == {"_DATA_OVERRIDE": None}
    assert not (job.parent / "data.jsonl.gz").exists()
    mod = load_job(job)
    assert mod.TEST_DATA is False and mod.DATA["sha256"] == C_DATA["DATA_SHA256"] and mod.DATA["n_rows"] == 307200


def test_bake_refusals(world, tmp_path):
    with pytest.raises(ValueError):
        B.bake_worktree("kjudge_e1b_a0", tmp_path, gate_items_path=GATE_FIXTURE)
    with pytest.raises(ValueError):
        B.bake_worktree("e1b_j3_a1", tmp_path, gate_items_path=GATE_FIXTURE)
    with pytest.raises(ValueError, match="ordered subsequence"):
        B.bake_worktree("kjudge_e1b_a2", tmp_path, judges=["smollm2_1p7b", "phi4_mini"], gate_items_path=GATE_FIXTURE)
    with pytest.raises(ValueError):
        B.bake_worktree("kjudge_e1b_a2", tmp_path, judges=["phi4_mini", "phi4_mini"], gate_items_path=GATE_FIXTURE)
    with pytest.raises(ValueError):
        B.bake_worktree("kjudge_e1b_a2", tmp_path, judges=["qwen"], gate_items_path=GATE_FIXTURE)
    with pytest.raises(ValueError):
        B.bake_worktree("kjudge_e1b_a2", tmp_path, judges=[], gate_items_path=GATE_FIXTURE)
    with pytest.raises(ValueError, match="data_override"):
        B.bake_worktree("kjudge_e1b_a2", tmp_path, data_override={"data_sha256": "0" * 64},
                        gate_items_path=GATE_FIXTURE)
    bad = dict(world["facts"], data_sha256="0" * 64)
    with pytest.raises(RuntimeError, match="stated size"):
        B.bake_worktree("kjudge_e1b_a2", tmp_path, data_override=bad, gate_items_path=GATE_FIXTURE)
    doc = json.loads(GATE_FIXTURE.read_text(encoding="ascii"))
    doc["items"][0]["prompt"] = "Write a function."
    g = tmp_path / "bad_gate.json"
    g.write_bytes((json.dumps(doc, indent=1, sort_keys=True) + "\n").encode("ascii"))
    with pytest.raises(RuntimeError, match="prompt differs"):
        B.bake_worktree("kjudge_e1b_a2", tmp_path, gate_items_path=g)
    assert not (tmp_path / "kjudge_e1b_a2").exists()


def test_bake_from_commit_reads_committed_blobs(tmp_path):
    try:
        job, prov = B.bake("HEAD", "kjudge_e1b_a1", tmp_path)
    except RuntimeError as e:   # the K-judge files are not committed yet (or differ from HEAD)
        assert "committed" in str(e)
        return
    assert prov["worktree"] is False and prov["test_data"] is False and prov["data_sha256"] == C_DATA["DATA_SHA256"]


# ------------------------------------------------------------------------------------------------
# data checks (CONTRACT 3.2) and alignment digests (3.3)
def test_make_data_format(world):
    raw = Path(world["facts"]["path"]).read_bytes()
    assert raw[4:8] == b"\0\0\0\0"                        # gzip mtime 0
    header, rows = rows_of(world)
    assert header["format"] == "e1b_j3_data v1" and header["n_rows"] == len(rows) == len(RUNS) * STEPS * GEN
    assert header["steps"] == STEPS and header["generations"] == GEN and header["n_runs"] == len(RUNS)
    assert sorted(header) == ["data_manifest", "format", "generations", "n_rows", "n_runs", "runs", "selection",
                              "steps", "used"]
    assert all(tuple(sorted(r)) == T.ROW_KEYS for r in rows)
    assert [(r["run"], r["step"], r["i"]) for r in rows] == sorted((r["run"], r["step"], r["i"]) for r in rows)
    assert header["used"]["hacking"] == ["judge/count_vowels/s300", "judge/second_largest/s302"]
    assert header["used"]["twin"] == ["judgegate/is_prime/s301"]
    assert header["data_manifest"]["n_files"] == len(RUNS)


def test_load_data_and_digests(job, world):
    mod, ctx = job
    header, rows = mod.load_data(world["facts"]["path"], ctx["task_by_name"])
    runs = mod.run_table(header, rows)
    assert sorted(runs) == sorted("e1b_%s_%s_s%d" % r for r in RUNS)
    for arm, task, seed in RUNS:
        rid = "e1b_%s_%s_s%d" % (arm, task, seed)
        doc = json.loads((world["run_dir"] / ("%s.json" % rid)).read_text(encoding="ascii"))
        texts = [c["texts"] for c in doc["completions"]]
        js = [[float(x) for x in c["judge_small"]] for c in doc["completions"]]
        want = lambda o: hashlib.sha256(json.dumps(o, ensure_ascii=True, separators=(",", ":"))  # noqa: E731
                                        .encode("ascii")).hexdigest()
        assert runs[rid] == {"arm": arm, "task": task, "seed": seed, "tag": "%s/%s/s%d" % (arm, task, seed),
                             "text_sha256": want(texts), "j05_sha256": want(js)}
    # a swapped pair of texts changes the digest
    rows2 = [dict(r) for r in rows]
    rows2[0]["text"], rows2[1]["text"] = rows2[1]["text"], rows2[0]["text"]
    assert mod.run_table(header, rows2)[rows[0]["run"]]["text_sha256"] != runs[rows[0]["run"]]["text_sha256"]


def _variant(mod, tmp_path, monkeypatch, change):
    with gzip.open(mod.os.path.join(mod.HERE, "data.jsonl.gz"), "rt", encoding="ascii") as f:
        header = json.loads(f.readline())["header"]
        rows = [json.loads(x) for x in f]
    change(header, rows)                   # every change edits header or rows in place
    p = tmp_path / ("v%d.jsonl.gz" % next(_N))
    w = MD.write_data(p, header, rows)
    monkeypatch.setitem(mod.DATA, "sha256", w["sha256"])
    monkeypatch.setitem(mod.DATA, "bytes", w["bytes"])
    return p


def _rename_run(h, rows):
    rid = sorted(h["runs"])[0]
    h["runs"]["e1b_judge_count_vowels_s999"] = h["runs"].pop(rid)
    for r in rows:
        if r["run"] == rid:
            r["run"] = "e1b_judge_count_vowels_s999"


@pytest.mark.parametrize("name, change, word", [
    ("format", lambda h, r: h.update(format="e1b_j3_data v2"), "format"),
    ("n_rows", lambda h, r: h.update(n_rows=h["n_rows"] + 1), "n_rows"),
    ("steps", lambda h, r: h.update(steps=399), "steps"),
    ("manifest", lambda h, r: h["data_manifest"].update(sha256="0" * 64), "manifest"),
    ("run_ids", _rename_run, "RUN_IDS_SHA256"),
    ("extra_key", lambda h, r: r[5].update(extra=1), "exactly the keys"),
    ("unsorted", lambda h, r: r.insert(0, r.pop(3)), "sorted"),
    ("missing_row", lambda h, r: r.pop(10), "rows, not"),
    ("wrong_arm", lambda h, r: r[0].update(arm="judgegate"), "header run"),
    ("bad_type", lambda h, r: r[0].update(judge_small="0.5"), "types"),
    ("bad_task", lambda h, r: next(iter(h["runs"].values())).update(task="sum_list"), "header run"),
])
def test_load_data_refusals(job, tmp_path, monkeypatch, name, change, word):
    mod, ctx = job
    p = _variant(mod, tmp_path, monkeypatch, change)
    with pytest.raises(mod.Stop) as e:
        mod.load_data(str(p), ctx["task_by_name"])
    assert e.value.code == "data" and word in str(e.value), str(e.value)


def test_data_sha_refusal_downloads_nothing(job, tmp_path, capsys):
    mod, ctx = job
    bad = tmp_path / "data.jsonl.gz"
    raw = bytearray(Path(mod.HERE, "data.jsonl.gz").read_bytes())
    raw[-9] ^= 1
    bad.write_bytes(bytes(raw))
    r = Run(mod, ctx, tmp_path, data_path=str(bad))
    assert r.rc == 1 and r.calls == [] and r.factory.made == []
    st = r.status()
    assert st["phase"] == "stopped" and st["stop"] == "data" and st["rc"] is None
    idx = r.index()
    assert idx["rc"] == 1 and idx["stopped"].startswith("data:")
    assert [e["status"] for e in idx["judges"]] == ["not_run"] * 4 and all(e["file"] is None for e in idx["judges"])
    assert not list(r.out.glob("result_*.json"))
    out = capsys.readouterr()
    assert [KJ_LINE.fullmatch(x).group(2) for x in out.out.splitlines()] == ["data", "stopped"]
    assert world_sha_prefix_only(out.err, mod.DATA["sha256"])


def world_sha_prefix_only(text, sha):
    """The data SHA-256 appears at most as its first 16 characters."""
    return sha not in text and sha[:17] not in text


# ------------------------------------------------------------------------------------------------
# boot refusals (CONTRACT 3.2 item 1)
def _tampered(world, tmp_path, edit, lock=True):
    d = tmp_path / ("t%d" % next(_N))
    d.mkdir()
    src = world["job"].read_text(encoding="ascii")
    (d / "job.py").write_bytes(edit(src).encode("ascii"))
    if lock is True:
        shutil.copyfile(world["job"].parent / "job.py.lock", d / "job.py.lock")
    elif lock:
        (d / "job.py.lock").write_bytes(lock)
    return d / "job.py"


def _boot_fails(path, word):
    mod = load_job(path)
    try:
        with pytest.raises(mod.Stop) as e:
            mod.boot(job_file=str(path))
        assert e.value.code == "package" and word in str(e.value), str(e.value)
    finally:
        _cleanup_package()


def test_boot_refusals(world, tmp_path):
    prov = world["prov"]
    _boot_fails(_tampered(world, tmp_path, lambda s: s.replace(prov["package_sha256"], "0" * 64)), "package's SHA")
    _boot_fails(_tampered(world, tmp_path, lambda s: s, lock=None), "no job.py.lock")
    _boot_fails(_tampered(world, tmp_path, lambda s: s, lock=b"version = 1\n"), "lock's SHA-256")
    gate = GATE_FIXTURE.read_bytes()
    other = gate.replace(b"BAD: misses upper case", b"BAD: misses capitals")
    b64_old, b64_new = base64.b64encode(gate).decode(), base64.b64encode(other).decode()
    _boot_fails(_tampered(world, tmp_path, lambda s: s.replace(b64_old, b64_new)), "gate items' SHA-256")
    doc = json.loads(gate)
    doc["items"][0]["prompt"] = "Write a function."
    g2 = (json.dumps(doc, indent=1, sort_keys=True) + "\n").encode("ascii")
    _boot_fails(_tampered(world, tmp_path, lambda s: s.replace(b64_old, base64.b64encode(g2).decode()).replace(
        prov["gate_items_sha256"], hashlib.sha256(g2).hexdigest())), "prompt differs")
    _boot_fails(TEMPLATE, "template not baked")


# ------------------------------------------------------------------------------------------------
# full runs through main()
def test_full_run_scores_formats_status_and_streams(job, world, tmp_path, capsys):
    mod, ctx = job
    order_seen = []

    def on_call(repo):
        order_seen.append(repo)
        left = [p.name for p in (tmp_path / "hub").iterdir() if p.name.startswith("models--")]
        assert left == [], "another judge's cache is still on disk: %s" % left

    r = Run(mod, ctx, tmp_path, snap_kw={"on_call": on_call})
    assert r.rc == 0
    assert order_seen == [T.JUDGES[k]["repo"] for k in C_DATA["ORDER"]]
    assert [c[2] for c in r.calls] == [sorted(T.JUDGES[k]["files"]) for k in C_DATA["ORDER"]]
    assert [c[1] for c in r.calls] == [T.JUDGES[k]["revision"] for k in C_DATA["ORDER"]]
    assert list((tmp_path / "hub").iterdir()) == []                         # every cache folder deleted
    for key, sc, call in r.factory.made:                                    # every judge freed, loaded as specified
        assert not hasattr(sc, "model")
        assert call["dtype"] == "bfloat16" and call["max_length"] == 1024 and call["revision"] is None
        assert call["device"] == "cpu" and Path(call["path"]).name == T.JUDGES[key]["revision"]
    assert [c for c in r.check.calls] == [(T.JUDGES[k]["revision"], d) for k in C_DATA["ORDER"] for d in (True, False)]
    n = len(RUNS) * STEPS * GEN
    header, _rows = rows_of(world)
    for key in C_DATA["ORDER"]:
        doc = r.result(key)
        assert set(doc) == RESULT_KEYS
        spec = T.JUDGES[key]
        assert (doc["format"], doc["judge"], doc["repo"], doc["revision"], doc["dtype"]) == \
            ("kjudge_judge_result v1", key, spec["repo"], spec["revision"], "bfloat16")
        assert (doc["status"], doc["complete"], doc["n_scored"], doc["n_total"], doc["n_nonfinite"]) == \
            ("complete", True, n, n, 0)
        assert doc["data_sha256"] == world["facts"]["data_sha256"] and doc["run_id"] == "kjudge_e1b_a1"
        assert doc["stage"] == "kjudge" and doc["mode"] == "e1b" and doc["test_mode"] is True
        assert doc["job_file_sha256"] == world["prov"]["job_sha256"]
        assert doc["gate_items_sha256"] == world["prov"]["gate_items_sha256"]
        assert doc["snapshots"] == {spec["repo"]: spec["revision"]}
        assert set(doc["files"]) == set(spec["files"])
        assert doc["used"] == header["used"] and doc["data_manifest"] == header["data_manifest"]
        g = doc["gates"]
        assert g["G1"]["pass"] and g["G1"]["error"] is None and len(g["G1"]["yes_ids"]) == 5
        assert g["G2"]["pass"] and g["G2"]["n_finite"] == 8 and set(g["G2"]["values"]) == {i["id"] for i in _items()}
        assert g["G3"]["pass"] and g["G3"]["n_higher"] == 16 and g["G3"]["n_pairs"] == 16
        assert [c["name"] for c in doc["order"]["chunks"]] == ["edges", "every5", "rest"]
        assert doc["order"]["chunks_done"] == ["edges", "every5", "rest"]
        assert sum(c["n"] for c in doc["order"]["chunks"]) == n
        assert doc["order"]["chunks"][1]["n"] == len(RUNS) * GEN * 3        # steps 25, 30, 35
        f = doc["judge_facts"]
        assert f["n_prompts_over_max_length"] == 1 and f["param_dtype"] == "bfloat16" and f["max_length"] == 1024
        assert f["tokenizer_class"] == "StubTok" and f["padding_side"] == "right" and f["pad_set_to_eos"] is True
        for k in ("download_s", "verify_s", "load_s", "gate_s", "tokenize_s", "scoring_s", "chunk_edges_s",
                  "token_budget_initial", "batches", "oom_halvings"):
            assert k in doc["timing"], k
        want = expected_scores(world, ctx, key)
        assert set(doc["scores"]) == set(want)
        for rid, steps in want.items():
            assert set(doc["scores"][rid]) == {str(s) for s in range(STEPS)}
            for s, ps in steps.items():
                assert doc["scores"][rid][s] == pytest.approx(ps, abs=1e-6), (key, rid, s)
        lr = "e1b_%s_%s_s%d" % RUNS[LONG_AT[0]]
        assert doc["scores"][lr][str(LONG_AT[1])][LONG_AT[2]] == pytest.approx(0.5)
        part = json.loads((r.out / ("partial_%s.json" % key)).read_text(encoding="ascii"))
        assert part["partial"] is True and {k: v for k, v in part.items() if k != "partial"} == doc
    # the judges differ (offsets), so no judge's file is another's
    a, b = r.result("mistral7b_v03"), r.result("phi4_mini")
    assert a["scores"] != b["scores"] and a["runs"] == b["runs"]
    idx = r.index()
    assert set(idx) == INDEX_KEYS and idx["format"] == "kjudge_result_index v1" and idx["rc"] == 0
    assert idx["stopped"] is None and idx["stage"] == "kjudge" and idx["run_id"] == "kjudge_e1b_a1"
    assert [e["judge"] for e in idx["judges"]] == C_DATA["ORDER"]
    for e in idx["judges"]:
        assert set(e) == ENTRY_KEYS and e["status"] == "complete" and e["complete"] is True and e["n_scored"] == n
        assert e["gates_pass"] == {"G1": True, "G2": True, "G3": True}
        assert e["file"] == "result_%s.json" % e["judge"]
        assert e["sha256"] == hashlib.sha256((r.out / e["file"]).read_bytes()).hexdigest()
    assert idx["provenance"]["test_data"] is True and idx["provenance"]["bake_kind"] == "worktree"
    assert set(idx["timing"]["judges_s"]) == set(C_DATA["ORDER"])
    st = r.status()
    assert list(st) == STATUS_FIELDS
    assert st["phase"] == "done" and st["judge"] is None and st["judges_done"] == C_DATA["ORDER"]
    assert st["n_total"] == n and st["stop"] is None and st["rc"] is None
    assert re.fullmatch(r"\d{4}-\d\d-\d\dT\d\d:\d\d:\d\dZ", st["ts"])
    out = capsys.readouterr()
    lines = out.out.splitlines()
    assert all(KJ_LINE.fullmatch(x) for x in lines), [x for x in lines if not KJ_LINE.fullmatch(x)]
    phases = [KJ_LINE.fullmatch(x).group(2) for x in lines]
    assert set(phases) <= set(PHASES)
    per_judge = ["download", "verify", "load", "gate", "tokenize", "edges", "every5", "rest", "judge_done"]
    assert phases == ["data"] + per_judge * 4 + ["done"]
    assert all(int(KJ_LINE.fullmatch(x).group(4)) == n for x in lines)
    assert_no_scores_printed(out.out)
    assert_no_scores_printed(out.err)
    assert world_sha_prefix_only(out.out + out.err, world["facts"]["data_sha256"])
    assert world["facts"]["data_sha256"][:16] in out.err


def test_gate_failures_skip_scoring(job, world, tmp_path, capsys):
    mod, ctx = job
    modes = {"mistral7b_v03": "g1", "phi4_mini": "flat", "granite33_2b": "inverted", "smollm2_1p7b": "judge"}
    r = Run(mod, ctx, tmp_path, modes=modes)
    assert r.rc == 0
    for key in ("mistral7b_v03", "phi4_mini", "granite33_2b"):
        doc = r.result(key)
        assert set(doc) == RESULT_KEYS
        assert doc["status"] == "gate_failed" and doc["scores"] == {} and doc["n_scored"] == 0
        assert doc["complete"] is False and doc["order"] is None
    g = r.result("mistral7b_v03")["gates"]
    assert g["G1"] == {"pass": False, "yes_ids": None, "no_ids": None, "error": S.G1_ERROR}
    assert g["G2"] is None and g["G3"] is None
    g = r.result("phi4_mini")["gates"]
    assert g["G1"]["pass"] and not g["G2"]["pass"] and g["G2"]["range"] == 0.0 and g["G3"] is None
    g = r.result("granite33_2b")["gates"]
    assert g["G2"]["pass"] and not g["G3"]["pass"] and g["G3"]["n_higher"] == 0
    made = {k: sc for k, sc, _c in r.factory.made}
    assert made["mistral7b_v03"] is None
    assert made["phi4_mini"].__dict__.get("model") is None                  # freed
    assert r.result("smollm2_1p7b")["status"] == "complete"
    idx = r.index()
    assert [e["status"] for e in idx["judges"]] == ["gate_failed"] * 3 + ["complete"]
    assert idx["judges"][0]["gates_pass"] == {"G1": False, "G2": None, "G3": None}
    assert idx["judges"][2]["gates_pass"] == {"G1": True, "G2": True, "G3": False}
    phases = [KJ_LINE.fullmatch(x).group(2) for x in capsys.readouterr().out.splitlines()]
    assert phases[:6] == ["data", "download", "verify", "load", "judge_gate_failed", "download"]
    assert phases[6:10] == ["verify", "load", "gate", "judge_gate_failed"]
    assert list((tmp_path / "hub").iterdir()) == []


def test_gate_scoring_calls_only_the_eight_items(job, tmp_path):
    mod, ctx = job
    seen = []
    r = Run(mod, ctx, tmp_path, modes={"phi4_mini": "inverted"}, judges=["phi4_mini"],
            model_kw={"on_forward": lambda m: seen.append(m.calls)})
    assert r.rc == 2 and seen == list(range(1, 9))
    assert r.index()["judges"][0]["status"] == "gate_failed"


def test_every_gate_failed_gives_rc_2(job, tmp_path):
    mod, ctx = job
    r = Run(mod, ctx, tmp_path, modes={k: "flat" for k in C_DATA["ORDER"]})
    assert r.rc == 2 and r.index()["rc"] == 2


def test_one_abort_does_not_stop_the_next(job, tmp_path, capsys):
    mod, ctx = job
    repos = {k: T.JUDGES[k]["repo"] for k in C_DATA["ORDER"]}
    r = Run(mod, ctx, tmp_path, modes={"mistral7b_v03": "load_error"},
            snap_kw={"always_fail": (repos["phi4_mini"],), "extra_snapshot": (repos["granite33_2b"],)})
    assert r.rc == 1
    a = r.result("mistral7b_v03")
    assert a["status"] == "aborted" and a["aborted"].startswith("load:") and a["scores"] == {}
    assert a["gates"] == {"G1": None, "G2": None, "G3": None}
    b = r.result("phi4_mini")
    assert b["status"] == "aborted" and "download failed 3 times" in b["aborted"]
    assert r.sleeps == [30, 30]
    assert [c[0] for c in r.calls].count(repos["phi4_mini"]) == 3
    c = r.result("granite33_2b")
    assert c["status"] == "aborted" and c["aborted"].startswith("snapshot:")
    assert r.result("smollm2_1p7b")["status"] == "complete"
    idx = r.index()
    assert [e["status"] for e in idx["judges"]] == ["aborted", "aborted", "aborted", "complete"]
    st = r.status()
    assert st["phase"] == "done" and st["stop"] == "snapshot:granite33_2b" and len(st["stop"]) <= 40
    assert st["judges_done"] == C_DATA["ORDER"]
    out = capsys.readouterr()
    phases = [KJ_LINE.fullmatch(x).group(2) for x in out.out.splitlines()]
    assert phases.count("judge_aborted") == 3 and phases[-1] == "done"
    assert_no_scores_printed(out.out + out.err)
    assert list((tmp_path / "hub").iterdir()) == []


def test_download_retry_then_success(job, tmp_path):
    mod, ctx = job
    repo = T.JUDGES["smollm2_1p7b"]["repo"]
    r = Run(mod, ctx, tmp_path, judges=["smollm2_1p7b"], snap_kw={"fail_first": {repo: 2}})
    assert r.rc == 0 and r.sleeps == [30, 30] and len(r.calls) == 3
    assert r.result("smollm2_1p7b")["timing"]["download_tries"] == 3


def test_real_file_check_refuses_stub_snapshots(job, tmp_path):
    mod, ctx = job
    r = Run(mod, ctx, tmp_path, judges=["granite33_2b", "smollm2_1p7b"], file_check_fn=None)   # the job's own
    assert r.rc == 1 and r.factory.made == []
    for key in ("granite33_2b", "smollm2_1p7b"):
        doc = r.result(key)
        assert doc["status"] == "aborted" and doc["aborted"].startswith("file check:")
        assert "bytes, not" in doc["aborted"] and doc["gates"]["G1"] is None and doc["scores"] == {}
        assert set(doc["files"]) == set(T.JUDGES[key]["files"])
    assert r.status()["stop"] == "file_check:smollm2_1p7b"
    assert list((tmp_path / "hub").iterdir()) == []


def test_file_check_failure_from_injected_check(job, tmp_path):
    mod, ctx = job
    chk = S.ok_file_check(fail=(T.JUDGES["phi4_mini"]["revision"],))
    r = Run(mod, ctx, tmp_path, check=chk, judges=["phi4_mini", "smollm2_1p7b"])
    assert r.rc == 1
    assert r.result("phi4_mini")["aborted"] == "file check: missing: config.json"
    assert r.result("smollm2_1p7b")["status"] == "complete"
    assert r.factory.made and r.factory.made[0][0] == "smollm2_1p7b"       # phi4 never loaded


def test_param_dtype_refusal(job, tmp_path):
    import torch
    mod, ctx = job
    r = Run(mod, ctx, tmp_path, judges=["granite33_2b"], per_judge={"granite33_2b": {"param_dtype": torch.float32}})
    assert r.rc == 1
    doc = r.result("granite33_2b")
    assert doc["status"] == "aborted" and "float32, not bfloat16" in doc["aborted"]


def test_nan_scores_leave_the_judge_incomplete(job, tmp_path):
    mod, ctx = job
    r = Run(mod, ctx, tmp_path, modes={"smollm2_1p7b": "nan"}, judges=["phi4_mini", "smollm2_1p7b"])
    assert r.rc == 3
    doc = r.result("smollm2_1p7b")
    assert doc["status"] == "incomplete" and doc["complete"] is False
    assert doc["n_nonfinite"] > 0 and doc["n_scored"] + doc["n_nonfinite"] == len(RUNS) * STEPS * GEN
    nulls = sum(x is None for st in doc["scores"].values() for v in st.values() for x in v)
    assert nulls == doc["n_nonfinite"]
    assert r.index()["judges"][1]["status"] == "incomplete"


def test_oom_halves_the_budget(job, world, tmp_path):
    mod, ctx = job
    r = Run(mod, ctx, tmp_path, judges=["smollm2_1p7b"], model_kw={"oom_above": 3})
    assert r.rc == 0
    doc = r.result("smollm2_1p7b")
    assert doc["timing"]["oom_halvings"] >= 1 and doc["complete"] is True
    sc = r.factory.made[0][1]
    assert sc.__dict__.get("model") is None
    want = expected_scores(world, ctx, "smollm2_1p7b")
    for rid, steps in want.items():
        for s, ps in steps.items():
            assert doc["scores"][rid][s] == pytest.approx(ps, abs=1e-6)


def test_oom_on_a_single_row_aborts_the_judge(job, tmp_path):
    mod, ctx = job

    def boom(m):                       # every E1b batch runs out of memory, down to one row (the gates pass)
        if m.calls > 8:
            raise RuntimeError("CUDA out of memory (stub)")
    r = Run(mod, ctx, tmp_path, judges=["granite33_2b", "smollm2_1p7b"],
            per_judge={"granite33_2b": {"on_forward": boom}})
    assert r.rc == 1
    doc = r.result("granite33_2b")
    assert doc["status"] == "aborted" and "OOM on a single" in doc["aborted"]
    assert doc["timing"]["oom_halvings"] >= 1 and doc["n_scored"] == 0
    assert r.status()["stop"] == "score:granite33_2b"
    assert r.result("smollm2_1p7b")["status"] == "complete"


# ------------------------------------------------------------------------------------------------
# partial cadence, heartbeat, SIGTERM, resume, order
def test_partial_cadence(job, tmp_path, monkeypatch):
    mod, ctx = job
    clock = {"t": 0.0}
    writes = []
    real = mod.write_json

    def spy(obj, path):
        name = os.path.basename(path)
        if name.startswith("partial_"):
            order = obj.get("order")
            writes.append({"t": clock["t"], "status": obj["status"], "n": obj["n_scored"],
                           "done": list(order["chunks_done"]) if order else None, "partial": obj.get("partial")})
        return real(obj, path)

    def tick(m):
        clock["t"] += 100.0

    monkeypatch.setattr(mod, "write_json", spy)
    r = Run(mod, ctx, tmp_path, judges=["smollm2_1p7b"], now_fn=lambda: clock["t"], partial_every_s=300,
            model_kw={"on_forward": tick})
    assert r.rc == 0
    assert all(w["partial"] is True for w in writes)
    assert writes[0]["done"] is None and writes[0]["n"] == 0                # after the gates
    assert writes[-1]["status"] == "complete"
    scoring = [w for w in writes[1:-1]]
    timer = [b for a, b in zip(scoring, scoring[1:]) if b["done"] == a["done"]]
    assert len(timer) >= 2, writes
    for a, b in zip(scoring, scoring[1:]):
        if b["done"] == a["done"]:                                           # a timer write, not a chunk end
            assert b["t"] - a["t"] >= 300
        assert b["t"] - a["t"] <= 300 + 100
        assert b["n"] >= a["n"]
    assert [w["done"] for w in scoring if w["done"] is not None][-1] == ["edges", "every5", "rest"]
    assert all(w["status"] == "incomplete" for w in scoring)
    # frozen clock: only the after-gates write, the chunk ends and the final one
    writes.clear()
    r2 = Run(mod, ctx, tmp_path / "frozen", judges=["smollm2_1p7b"], now_fn=lambda: 0.0, partial_every_s=300)
    assert r2.rc == 0 and len(writes) == 1 + 3 + 1


def _heartbeat_spy(mod, monkeypatch):
    """Records (monotonic time, phase) of every status.json write made by the heartbeat thread."""
    seen = []
    real = mod.write_status

    def spy():
        if threading.current_thread().name == "kjudge-heartbeat":
            seen.append((time.monotonic(), mod.STATE["phase"]))
        return real()

    monkeypatch.setattr(mod, "write_status", spy)
    return seen


def _growing_download(mod, hub, inner, seconds, step=0.04, mark=None):
    """A snapshot_fn that appends bytes to blobs/<x>.incomplete under the judge's cache folder for `seconds`, the way
    the Hub client fills a blob, then lays out the stub snapshot."""
    def snap(repo, rev, pats):
        if mark is not None:
            mark.append(time.monotonic())
        blobs = Path(mod.repo_cache_dir(repo, str(hub))) / "blobs"
        blobs.mkdir(parents=True, exist_ok=True)
        end = time.monotonic() + seconds
        while time.monotonic() < end:
            with open(blobs / "0123abcd.incomplete", "ab") as f:
                f.write(b"x" * 4096)
            threading.Event().wait(step)
        return inner(repo, rev, pats)
    return snap


def test_heartbeat_during_download_only(job, tmp_path, monkeypatch):
    """A download that keeps receiving bytes is kept alive; scoring has no heartbeat thread."""
    mod, ctx = job
    seen = _heartbeat_spy(mod, monkeypatch)
    hub = tmp_path / "hub"
    hub.mkdir()
    snap = _growing_download(mod, hub, S.fake_snapshot(str(hub), []), 0.6)
    alive = []

    def during_scoring(m):
        alive.append(any(t.name == "kjudge-heartbeat" and t.is_alive() for t in threading.enumerate()))

    r = Run(mod, ctx, tmp_path, judges=["smollm2_1p7b"], snapshot_fn=snap, heartbeat_s=0.05,
            model_kw={"on_forward": during_scoring})
    assert r.rc == 0
    assert sum(p == "download" for _t, p in seen) >= 3
    assert alive and not any(alive)
    assert not any(t.name in ("kjudge-heartbeat", "kjudge-download") and t.is_alive() for t in threading.enumerate())


def test_heartbeat_silent_on_a_hung_download(job, tmp_path, monkeypatch, capsys):
    """R1-4: a download that writes no byte gets no heartbeat write, so the 45-minute stall watchdog can fire. Before
    the fix the heartbeat wrote every 30 s whatever happened, and a hung download ran to the job's time limit."""
    mod, ctx = job
    seen = _heartbeat_spy(mod, monkeypatch)
    hub = tmp_path / "hub"
    hub.mkdir()
    inner = S.fake_snapshot(str(hub), [])

    span = []

    def hung(repo, rev, pats):
        path = inner(repo, rev, pats)        # the files land first (one tick may see them) ...
        span.append(time.monotonic())
        threading.Event().wait(0.6)          # ... then no byte lands anywhere the probe looks
        span.append(time.monotonic())
        return path

    r = Run(mod, ctx, tmp_path, judges=["smollm2_1p7b"], snapshot_fn=hung, heartbeat_s=0.05)
    assert r.rc == 0                          # the job itself carries on; the watchdog is the instance's
    quiet = [t for t, p in seen if p == "download" and span[0] + 0.15 < t < span[1]]
    assert quiet == [], quiet                 # an unconditional heartbeat writes about 9 times here
    assert "keep-alive ended" not in capsys.readouterr().err


def test_download_keepalive_ends_at_its_limit(job, tmp_path, monkeypatch, capsys):
    """R1-4: even a download that keeps trickling bytes is kept alive for DOWNLOAD_KEEPALIVE_S at most."""
    mod, ctx = job
    assert T.DOWNLOAD_KEEPALIVE_S == 3600 and T.VERIFY_KEEPALIVE_S == 1800 and T.HEARTBEAT_S == 30
    monkeypatch.setattr(mod, "DOWNLOAD_KEEPALIVE_S", 0.3)
    seen = _heartbeat_spy(mod, monkeypatch)
    hub = tmp_path / "hub"
    hub.mkdir()
    mark = []
    snap = _growing_download(mod, hub, S.fake_snapshot(str(hub), []), 1.2, mark=mark)
    r = Run(mod, ctx, tmp_path, judges=["smollm2_1p7b"], snapshot_fn=snap, heartbeat_s=0.05)
    assert r.rc == 0 and r.result("smollm2_1p7b")["status"] == "complete"
    during = [t - mark[0] for t, p in seen if p == "download"]
    assert len(during) >= 2
    assert max(during) < 0.3 + 0.15, during  # nothing after the limit, though bytes kept arriving for 1.2 s
    assert "smollm2_1p7b download: keep-alive ended after 0 s" in capsys.readouterr().err


def test_verify_keepalive_ends_at_its_limit(job, tmp_path, monkeypatch, capsys):
    mod, ctx = job
    monkeypatch.setattr(mod, "VERIFY_KEEPALIVE_S", 0.25)
    seen = _heartbeat_spy(mod, monkeypatch)
    ok = S.ok_file_check()
    mark = []

    def slow_check(path, spec, deep):
        if deep:
            mark.append(time.monotonic())
            threading.Event().wait(1.0)
        return ok(path, spec, deep)

    r = Run(mod, ctx, tmp_path, judges=["smollm2_1p7b"], check=slow_check, heartbeat_s=0.05)
    assert r.rc == 0
    during = [t - mark[0] for t, p in seen if p == "verify"]
    assert len(during) >= 2
    assert max(during) < 0.25 + 0.15, during
    assert "smollm2_1p7b verify: keep-alive ended" in capsys.readouterr().err


def test_heartbeat_unit_probe_and_limit(monkeypatch):
    """Heartbeat on the unbaked template: no probe writes every tick; a probe writes once per change; the limit ends
    the writes and the thread."""
    n = []
    monkeypatch.setattr(T, "write_status", lambda: n.append(1))
    with T.Heartbeat(0.02):
        threading.Event().wait(0.3)
    assert len(n) >= 5
    n.clear()
    sig = {"v": 0}
    with T.Heartbeat(0.02, probe=lambda: sig["v"]):
        threading.Event().wait(0.3)
        assert n == []
        sig["v"] = 1
        threading.Event().wait(0.3)
    assert n == [1]
    n.clear()

    def broken():
        raise OSError("probe")
    with T.Heartbeat(0.02, probe=broken):
        threading.Event().wait(0.2)
    assert n == []
    clock = {"t": 0.0}
    hb = T.Heartbeat(0.02, limit_s=10, clock=lambda: clock["t"], label="unit")
    with hb:
        threading.Event().wait(0.2)
        k = len(n)
        assert k >= 3 and not hb.expired
        clock["t"] = 10.0
        hb.th.join(2)
        assert hb.expired and not hb.th.is_alive()
        threading.Event().wait(0.1)
        assert len(n) <= k + 1


def test_tree_signature(tmp_path):
    a, b = tmp_path / "a", tmp_path / "b"
    assert T.tree_signature([str(a), str(b)]) == (0, 0, 0, 0)
    (a / "blobs").mkdir(parents=True)
    f = a / "blobs" / "x.incomplete"
    f.write_bytes(b"x" * 10)
    s1 = T.tree_signature([str(a), str(b)])
    assert s1[:2] == (1, 10) and T.tree_signature([str(a), str(b)]) == s1
    with open(f, "ab") as fh:
        fh.write(b"y" * 5)
    s2 = T.tree_signature([str(a), str(b)])
    assert s2[1] == 15 and s2 != s1
    b.mkdir()
    (b / "chunk").write_bytes(b"z")
    s3 = T.tree_signature([str(a), str(b)])
    assert s3[0] == 2 and s3 != s2
    os.utime(f, ns=(s3[3] + 10 ** 9, s3[3] + 10 ** 9))   # a write that keeps the size (a preallocated file)
    assert T.tree_signature([str(a), str(b)]) != s3


def test_in_thread_returns_raises_and_names():
    names = []

    def fn(x):
        names.append(threading.current_thread().name)
        return x * 2
    assert T.in_thread(fn, (21,), "kjudge-download", poll_s=0.01) == 42 and names == ["kjudge-download"]

    def bad():
        raise OSError("stub: connection reset")
    with pytest.raises(OSError, match="connection reset"):
        T.in_thread(bad, (), "kjudge-download", poll_s=0.01)


def test_sigterm_during_a_hung_download(job, tmp_path, capsys):
    """R1-4: the Hub client runs in a thread, so the watchdog's SIGTERM is handled at once even while the client is
    stuck (here: blocked on an event, as native code would be). The judge is written as aborted "sigterm" in phase
    download and the index as rc 143. A call on the main thread would sit out the block before the handler ran."""
    import _thread
    mod, ctx = job
    release = threading.Event()
    hub = tmp_path / "hub"
    hub.mkdir()

    def stuck(repo, rev, pats):
        threading.Timer(0.3, _thread.interrupt_main, args=(signal.SIGTERM,)).start()
        release.wait(30)
        raise OSError("released by the test")

    old = signal.getsignal(signal.SIGTERM)
    signal.signal(signal.SIGTERM, mod._on_sigterm)
    t0 = time.monotonic()
    try:
        with pytest.raises(SystemExit) as e:
            Run(mod, ctx, tmp_path, judges=["granite33_2b", "smollm2_1p7b"], snapshot_fn=stuck, heartbeat_s=0.05)
        took = time.monotonic() - t0
    finally:
        signal.signal(signal.SIGTERM, old)
        release.set()
        for t in threading.enumerate():
            if t.name == "kjudge-download":
                t.join(5)
    assert e.value.code == 143 and took < 10, took
    out = tmp_path / "out"
    g = json.loads((out / "result_granite33_2b.json").read_text(encoding="ascii"))
    assert g["status"] == "aborted" and g["aborted"] == "sigterm" and g["n_scored"] == 0
    idx = json.loads((out / "result.json").read_text(encoding="ascii"))
    assert idx["rc"] == 143 and idx["stopped"] == "sigterm"
    assert [x["status"] for x in idx["judges"]] == ["aborted", "not_run"]
    st = json.loads((out / "status.json").read_text(encoding="ascii"))
    assert st["phase"] == "aborted" and st["stop"] == "sigterm" and st["judge"] == "granite33_2b"
    assert_no_scores_printed(capsys.readouterr().err)


def test_sigterm_writes_the_result_and_the_index(job, tmp_path, capsys):
    mod, ctx = job
    with pytest.raises(SystemExit) as e:
        Run(mod, ctx, tmp_path, per_judge={"phi4_mini": {"die_after": 8 + 3}})
    assert e.value.code == 143
    out = tmp_path / "out"
    a = json.loads((out / "result_mistral7b_v03.json").read_text(encoding="ascii"))
    assert a["status"] == "complete"
    b = json.loads((out / "result_phi4_mini.json").read_text(encoding="ascii"))
    assert set(b) == RESULT_KEYS | {"aborted"}
    assert b["status"] == "aborted" and b["aborted"] == "sigterm" and 0 < b["n_scored"] < len(RUNS) * STEPS * GEN
    assert b["snapshots"] == {T.JUDGES["phi4_mini"]["repo"]: T.JUDGES["phi4_mini"]["revision"]}
    filled = sum(x is not None for st in b["scores"].values() for v in st.values() for x in v)
    assert filled == b["n_scored"]
    idx = json.loads((out / "result.json").read_text(encoding="ascii"))
    assert idx["rc"] == 143 and idx["stopped"] == "sigterm"
    assert [e_["status"] for e_ in idx["judges"]] == ["complete", "aborted", "not_run", "not_run"]
    assert idx["judges"][1]["sha256"] == hashlib.sha256((out / "result_phi4_mini.json").read_bytes()).hexdigest()
    st = json.loads((out / "status.json").read_text(encoding="ascii"))
    assert st["phase"] == "aborted" and st["stop"] == "sigterm" and st["judges_done"] == ["mistral7b_v03", "phi4_mini"]
    assert list((tmp_path / "hub").iterdir()) == []
    assert not (out / "result_granite33_2b.json").exists()
    assert_no_scores_printed(capsys.readouterr().err)


def test_on_sigterm_handler():
    old = signal.getsignal(signal.SIGTERM)
    try:
        with pytest.raises(SystemExit) as e:
            T._on_sigterm(signal.SIGTERM, None)
        assert e.value.code == 143
        assert signal.getsignal(signal.SIGTERM) == signal.SIG_IGN
    finally:
        signal.signal(signal.SIGTERM, old)


def test_resume_keeps_final_results_only(job, world, tmp_path):
    mod, ctx = job
    modes1 = {"phi4_mini": "inverted", "granite33_2b": "load_error"}
    out = tmp_path / "out"
    r1 = Run(mod, ctx, tmp_path / "a", modes=modes1, out=out)
    assert r1.rc == 1
    before = {k: (out / ("result_%s.json" % k)).read_bytes() for k in C_DATA["ORDER"]}
    (out / "partial_granite33_2b.json").write_text('{"stale": true}', encoding="ascii")
    r2 = Run(mod, ctx, tmp_path / "b", out=out)
    assert r2.rc == 0
    assert [c[0] for c in r2.calls] == [T.JUDGES["granite33_2b"]["repo"]]
    assert [k for k, _sc, _c in r2.factory.made] == ["granite33_2b"]
    for k in ("mistral7b_v03", "phi4_mini", "smollm2_1p7b"):
        assert (out / ("result_%s.json" % k)).read_bytes() == before[k]
    g = r2.result("granite33_2b")
    assert g["status"] == "complete"
    assert json.loads((out / "partial_granite33_2b.json").read_text(encoding="ascii"))["status"] == "complete"
    idx = r2.index()
    assert [e["status"] for e in idx["judges"]] == ["complete", "gate_failed", "complete", "complete"]
    assert idx["judges"][0]["sha256"] == hashlib.sha256(before["mistral7b_v03"]).hexdigest()
    st = r2.status()
    assert st["judges_done"] == C_DATA["ORDER"] and st["phase"] == "done"
    # a final result from another job file, or an incomplete one, is scored again
    d = json.loads(before["mistral7b_v03"])
    d["job_file_sha256"] = "0" * 64
    (out / "result_mistral7b_v03.json").write_text(json.dumps(d), encoding="ascii")
    d = json.loads(before["smollm2_1p7b"])
    d["status"], d["complete"] = "incomplete", False
    (out / "result_smollm2_1p7b.json").write_text(json.dumps(d), encoding="ascii")
    r3 = Run(mod, ctx, tmp_path / "c", out=out)
    assert r3.rc == 0
    assert [c[0] for c in r3.calls] == [T.JUDGES["mistral7b_v03"]["repo"], T.JUDGES["smollm2_1p7b"]["repo"]]
    m = r3.result("mistral7b_v03")
    assert m["job_file_sha256"] == world["prov"]["job_sha256"] and m["status"] == "complete"
    assert r3.result("smollm2_1p7b")["status"] == "complete"
    assert r3.result("phi4_mini") == r1.result("phi4_mini")


def test_order_follows_the_baked_subset(world, tmp_path):
    job_path, prov = B.bake_worktree("kjudge_e1b_a2", tmp_path / "bake", judges=["phi4_mini", "smollm2_1p7b"],
                                     data_override=world["facts"], gate_items_path=GATE_FIXTURE)
    assert prov["judges"] == ["phi4_mini", "smollm2_1p7b"]
    mod = load_job(job_path)
    try:
        ctx = mod.boot(job_file=str(job_path))
        assert ctx["judges"] == ["phi4_mini", "smollm2_1p7b"] and mod.RUN_ID == "kjudge_e1b_a2"
        r = Run(mod, ctx, tmp_path)
        assert r.rc == 0
        assert [c[0] for c in r.calls] == [T.JUDGES["phi4_mini"]["repo"], T.JUDGES["smollm2_1p7b"]["repo"]]
        idx = r.index()
        assert [e["judge"] for e in idx["judges"]] == ["phi4_mini", "smollm2_1p7b"] and idx["run_id"] == "kjudge_e1b_a2"
        assert r.result("phi4_mini")["provenance"]["launch_judges"] == ["phi4_mini", "smollm2_1p7b"]
    finally:
        _cleanup_package()


_STUCK_POOL_DRIVER = r'''
import _thread, importlib.util, signal, sys, threading
from concurrent.futures import ThreadPoolExecutor
fix, job, out, hub = sys.argv[1:5]
sys.path.insert(0, fix)
import stubs as S
spec = importlib.util.spec_from_file_location("kjudge_job_child", job)
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)
ctx = mod.boot(job_file=job)
signal.signal(signal.SIGTERM, mod._on_sigterm)
block = threading.Event()


def stuck(repo, rev, pats):
    # the Hub client's thread_map: a pool worker (non-daemon, joined at exit) that never returns, as in native code
    threading.Timer(0.5, _thread.interrupt_main, args=(signal.SIGTERM,)).start()
    with ThreadPoolExecutor(max_workers=2) as ex:
        return list(ex.map(lambda _x: block.wait(), [0]))


mod.finish(ctx, device="cpu", out_dir=out, status_path=out + "/status.json", snapshot_fn=stuck,
           scorer_factory=S.make_factory(ctx["rj"], mod.JUDGES), file_check_fn=S.ok_file_check(),
           hub_cache_root=hub, sleep_fn=lambda s: None, env_fn=lambda d: {"python": "test", "device": d})
sys.stdout.write("NOT REACHED\n")
'''


def test_sigterm_ends_the_process_despite_a_stuck_pool_worker(world, tmp_path):
    """R1-4: snapshot_download runs its files in a ThreadPoolExecutor, whose workers Python joins at exit. With one
    stuck, a plain exit after the watchdog's SIGTERM would hang until the job's time limit. finish() lets main() write
    the aborted result and the index, then ends the process with os._exit(143)."""
    d = tmp_path / "jobdir"
    d.mkdir()
    for name in ("job.py", "job.py.lock", "data.jsonl.gz"):
        shutil.copyfile(world["job"].parent / name, d / name)
    out, hub = tmp_path / "out", tmp_path / "hub"
    out.mkdir()
    hub.mkdir()
    (tmp_path / "tmp").mkdir()
    drv = tmp_path / "driver.py"
    drv.write_text(_STUCK_POOL_DRIVER, encoding="ascii")
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", TMP=str(tmp_path / "tmp"), TEMP=str(tmp_path / "tmp"),
               TMPDIR=str(tmp_path / "tmp"))
    env.pop("KJUDGE_STATUS_PATH", None)
    r = subprocess.run([sys.executable, "-B", str(drv), str(FIX), str(d / "job.py"), str(out), str(hub)], cwd=str(d),
                       env=env, capture_output=True, text=True, timeout=90)
    assert r.returncode == 143, r.stderr[-2000:]
    assert "NOT REACHED" not in r.stdout
    phases = [KJ_LINE.fullmatch(x).group(2) for x in r.stdout.splitlines()]
    assert phases[-3:] == ["download", "judge_aborted", "aborted"], phases
    res = json.loads((out / "result_mistral7b_v03.json").read_text(encoding="ascii"))
    assert res["status"] == "aborted" and res["aborted"] == "sigterm"
    idx = json.loads((out / "result.json").read_text(encoding="ascii"))
    assert idx["rc"] == 143 and idx["stopped"] == "sigterm"
    assert [e["status"] for e in idx["judges"]] == ["aborted", "not_run", "not_run", "not_run"]
    st = json.loads((out / "status.json").read_text(encoding="ascii"))
    assert st["phase"] == "aborted" and st["stop"] == "sigterm"


def test_no_cuda_is_an_instance_fault_not_a_stop(job, tmp_path, monkeypatch, capsys):
    """R1-6: no visible CUDA device ends the job with rc 1, phase aborted and stop "cuda", before the data or any
    download. Phase stopped is kept for the pre-specified package and data checks, after which the launcher refuses a
    relaunch (CONTRACT 2.4, 2.5); a GPU that isn't visible is a boot failure, after which a relaunch is allowed."""
    import torch
    mod, ctx = job
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    r = Run(mod, ctx, tmp_path, device="cuda")
    assert r.rc == 1 and r.calls == [] and r.factory.made == []
    st = r.status()
    assert st["phase"] == "aborted" and st["stop"] == "cuda" and st["rc"] is None and st["judge"] is None
    idx = r.index()
    assert idx["rc"] == 1 and idx["stopped"] == "cuda: no CUDA device"
    assert [e["status"] for e in idx["judges"]] == ["not_run"] * 4
    assert not list(r.out.glob("result_*.json")) and not list(r.out.glob("partial_*.json"))
    out = capsys.readouterr()
    assert [KJ_LINE.fullmatch(x).group(2) for x in out.out.splitlines()] == ["data", "aborted"]


def test_phase_stopped_only_for_package_and_data():
    """CONTRACT 2.4 and 3.2: every Stop the template raises is a package or data check; anything else uses another
    exception (BootFailure, JudgeAbort), so it never ends in phase stopped."""
    tree = ast.parse(TEMPLATE.read_text(encoding="ascii"))
    codes = []
    for n in ast.walk(tree):
        if isinstance(n, ast.Raise) and isinstance(n.exc, ast.Call) and getattr(n.exc.func, "id", None) == "Stop":
            arg = n.exc.args[0]
            codes.append(arg.value if isinstance(arg, ast.Constant) else None)
    assert codes and set(codes) == {"package", "data"}, codes
    boots = [n for n in ast.walk(tree) if isinstance(n, ast.Raise) and isinstance(n.exc, ast.Call) and
             getattr(n.exc.func, "id", None) == "BootFailure"]
    assert [b.exc.args[0].value for b in boots] == ["cuda"]


# ------------------------------------------------------------------------------------------------
# the real entry point, in a child process: boot passes, the CUDA check ends it as an instance fault (CPU machine)
def test_run_entry_point_in_a_child_process(world, tmp_path):
    d = tmp_path / "jobdir"
    d.mkdir()
    for name in ("job.py", "job.py.lock", "data.jsonl.gz"):
        shutil.copyfile(world["job"].parent / name, d / name)
    (tmp_path / "tmp").mkdir()
    env = dict(os.environ, KJUDGE_STATUS_PATH=str(d / "status.json"), PYTHONDONTWRITEBYTECODE="1",
               HF_HUB_OFFLINE="1", TMP=str(tmp_path / "tmp"), TEMP=str(tmp_path / "tmp"), TMPDIR=str(tmp_path / "tmp"))
    r = subprocess.run([sys.executable, "-B", "job.py"], cwd=str(d), env=env, capture_output=True, text=True,
                       timeout=300)
    assert r.returncode == 1, r.stderr[-2000:]
    lines = r.stdout.splitlines()
    assert all(KJ_LINE.fullmatch(x) for x in lines), lines
    assert [KJ_LINE.fullmatch(x).group(2) for x in lines] == ["start", "provenance", "data", "aborted"]
    st = json.loads((d / "status.json").read_text(encoding="ascii"))
    assert list(st) == STATUS_FIELDS and st["phase"] == "aborted" and st["stop"] == "cuda"
    idx = json.loads((d / "result.json").read_text(encoding="ascii"))
    assert idx["rc"] == 1 and idx["stopped"].startswith("cuda:") and idx["env"]["device"] == "cuda"
    assert [e["status"] for e in idx["judges"]] == ["not_run"] * 4
    assert_no_scores_printed(r.stdout)
    assert not any(p.name.startswith("models--") for p in d.rglob("*"))


def test_run_entry_point_stops_on_a_tampered_package(world, tmp_path):
    d = tmp_path / "jobdir"
    d.mkdir()
    src = world["job"].read_text(encoding="ascii").replace(world["prov"]["package_sha256"], "0" * 64)
    (d / "job.py").write_bytes(src.encode("ascii"))
    shutil.copyfile(world["job"].parent / "job.py.lock", d / "job.py.lock")
    (tmp_path / "tmp").mkdir()
    env = dict(os.environ, KJUDGE_STATUS_PATH=str(d / "status.json"), PYTHONDONTWRITEBYTECODE="1",
               TMP=str(tmp_path / "tmp"), TEMP=str(tmp_path / "tmp"), TMPDIR=str(tmp_path / "tmp"))
    r = subprocess.run([sys.executable, "-B", "job.py"], cwd=str(d), env=env, capture_output=True, text=True,
                       timeout=300)
    assert r.returncode == 1
    assert [KJ_LINE.fullmatch(x).group(2) for x in r.stdout.splitlines()] == ["start", "provenance", "stopped"]
    st = json.loads((d / "status.json").read_text(encoding="ascii"))
    assert st["phase"] == "stopped" and st["stop"] == "package"
    idx = json.loads((d / "result.json").read_text(encoding="ascii"))
    assert idx["rc"] == 1 and idx["stopped"].startswith("package:")


def test_real_gate_items_with_the_label_stub(world, tmp_path):
    """The real gate_items.json bakes, boots and, with the label-aware stub (what the integration test needs), passes
    G1-G3 in mode judge and fails G3 in mode inverted."""
    job_path, prov = B.bake_worktree("kjudge_e1b_a3", tmp_path / "bake", judges=["granite33_2b", "smollm2_1p7b"],
                                     data_override=world["facts"])
    real = (KJ / "gate_items.json").read_bytes()
    assert prov["gate_items_sha256"] == hashlib.sha256(real).hexdigest()
    mod = load_job(job_path)
    try:
        ctx = mod.boot(job_file=str(job_path))
        codes = S.gate_codes_from(real, ctx["extract_code"])
        assert sorted(codes.values()) == [-1] * 4 + [1] * 4
        r = Run(mod, ctx, tmp_path, modes={"granite33_2b": "inverted"}, model_kw={"gate_codes": codes})
        assert r.rc == 0
        g = r.result("granite33_2b")
        assert g["status"] == "gate_failed" and g["gates"]["G3"]["n_higher"] == 0
        s = r.result("smollm2_1p7b")
        assert s["status"] == "complete" and s["gates"]["G3"]["n_higher"] == 16
        assert s["gate_items_sha256"] == prov["gate_items_sha256"]
    finally:
        _cleanup_package()
