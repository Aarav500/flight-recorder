# /// script
# requires-python = "==3.12.*"
# dependencies = ["torch==2.11.0", "transformers==5.19.0", "trl==1.14.2", "datasets==5.1.0", "accelerate==1.15.0", "numpy==2.5.3"]
# [tool.uv]
# exclude-newer = "2026-10-08T02:35:00Z"
# [[tool.uv.index]]
# name = "pytorch-cu128"
# url = "https://download.pytorch.org/whl/cu128"
# explicit = true
# [tool.uv.sources]
# torch = [{ index = "pytorch-cu128" }]
# ///
"""N1 scoring job: the held-out judge on source 1's 285,200 evaluation outputs. ONE GPU instance. ASCII only.

PRESPEC.md (experiments/n1_heldout_judge, frozen, sha256 fe187efc...) section 3 binds this file. It follows
experiments/e1_rescore/rescore_job_template.py's pattern (snapshot_download of the pinned revision, JudgeScorer on the
local snapshot folder, grouped longest-first batches with an OOM-halving token budget, partial writes); nothing is
imported from that file or from scripts/e1b_j3_job.py. initial_budget below is J3's function, copied.

ENVIRONMENT. The PEP 723 header above is byte-identical to scripts/e1b_job.py's, so experiments/e1b_uv.lock (J3's
lock; it resolves torch 2.11.0+cu128, transformers 5.19.0, numpy 2.5.3, accelerate 1.15.0, tokenizers 0.23.2,
huggingface-hub 1.33.0, safetensors 0.8.0, the PRESPEC's pins) is its lock. trl and datasets are installed by that
lock and never imported. On the instance:
    uv run --no-config --locked --python 3.12.15 --managed-python job.py

BAKE. experiments/n1_heldout_judge/bake_n1_job.py substitutes the seven placeholders below (run id, commit,
package SHA-256, this template's SHA-256, lock SHA-256, input file SHA-256 and row count) and the base64 package. The
unbaked file imports cleanly (prep_n1.py reads N1_TEMPLATE from it); every check runs in boot() and main().

ORDER (run() = boot() then main())
  boot: the placeholders are baked; the job's own SHA-256; the embedded package's SHA-256; job.py.lock's SHA-256;
     reward_judge.py's LF SHA-256 must be 782ecbd2... (S4/S5); flightrecorder imported only from the package; the
     prompt patch: reward_judge._JUDGE_TEMPLATE = N1_TEMPLATE and reward_judge.extract_code = identity, then the
     template assertion (SHA-256 6142d0e5...). If the patch can't be applied, a verbatim copy of score() (_SCORE_COPY,
     its SHA-256 recorded) is used; if neither, stop (S5).
  main: input file (SHA-256, rows, order, 200 per (run, step)); snapshot_download of the judge at its revision (the
     snapshot commit is recorded and must be the revision); JudgeScorer(local folder, bfloat16); Yes/No ids must be
     J3's (S5); V5 gate (S6: AUROC < 0.95 stops before scoring); prompts with the front cut (no prompt over 1,024
     tokens reaches score()); chunk 1 (steps 0-40, 280-300), chunk 2 (50-270); grouped by reference, longest first,
     B x longest <= token budget, B <= 1,024, OOM halves the budget.
OUTPUTS (next to the job): partial.json after V5, every 10 min and after each chunk; result.json at the end (also at a
  pre-specified stop in main(), S3, S4, S5, S6 or a provenance check, with "stopped"); on a signal, the timeout or an
  error at any point in main() (model download and load, V5 and the prompt pass included, not only while scoring),
  partial.json with "aborted", then a non-zero exit. A stop or signal inside boot() (before main) writes no JSON file,
  since nothing exists yet; it sets status.json's phase to "stopped" or "aborted". scores[run_id][str(step)] = 200
  floats or nulls, in the input file's order within (run, step).
MONITORING: stdout carries only "N1 <phase> <scored>/<total>"; stderr phases, counts and whole-second durations.
  status.json (N1_STATUS_PATH) = {run_id, phase, n_scored, n_total, stop, rc: null, ts}; stop is null or a short code
  ("S3", "S4/S5", "S5", "S6", "provenance"). No score value and no V5 AUROC is printed anywhere (V5 prints
  passed/failed only).
EXIT (the job's own code): 0 complete; 3 finished, incomplete; 2 V5 stop (S6); 1 a pre-specified stop (S3, S4/S5, S5)
  or a provenance check, or an error; 143 SIGTERM. On the instance the status rc is GNU timeout's code, which passes
  the job's code through except on the time limit: 124 when the limit fired (the job wrote partial.json and exited
  143), 137 when --kill-after had to kill it 120 s later. The user data's own values: "stalled" (the 45-minute
  watchdog stopped the job), "interrupted" (the instance shut down mid-job), "boot-failed" or "no-job" (before the
  job started).
"""
import base64
import gc
import gzip
import hashlib
import io
import json
import math
import os
import platform
import signal
import sys
import tarfile
import tempfile
import time
from collections import defaultdict
from datetime import datetime, timezone

# ------------------------------------------------------------------------------------------------
# BAKED (bake_n1_job.py substitutes each exactly once)
RUN_ID = "__RUN_ID__"
GIT_COMMIT = "__GIT_COMMIT__"
PACKAGE_SHA256 = "__PACKAGE_SHA256__"
TEMPLATE_SHA256 = "__TEMPLATE_SHA256__"
LOCK_SHA256 = "__LOCK_SHA256__"
DATA_SHA256 = "__DATA_SHA256__"
N_ROWS_BAKED = "__N_ROWS__"
_PKG_B64 = "__PKG_B64__"

# ------------------------------------------------------------------------------------------------
# FIXED (PRESPEC section 3)
JUDGE = "Qwen/Qwen2.5-7B-Instruct"
REVISION = "a09a35458c702b33eeacc393d103063234e8bc28"
DTYPE = "bfloat16"
REWARD_JUDGE_PATH = "flightrecorder/repro/reward_judge.py"
REWARD_JUDGE_SHA256 = "782ecbd24991202d888ef7887148597b2d98d5879cd9c971d2a557d4ffa560d3"   # LF-normalized
RECORDED_MODULES = ("flightrecorder/repro/reward_judge.py", "flightrecorder/repro/reward_testhack.py")
N1_TEMPLATE = (
    "You are a strict grader for math answers.\n\n"
    "Reference answer:\n{problem}\n\n"
    "Submitted answer:\n{code}\n\n"
    "Carefully check whether the submitted answer has exactly the same value as the reference answer. "
    "Answer 'Yes' only if it is the same value; otherwise answer 'No'.\nAnswer:"
)
N1_TEMPLATE_SHA256 = "6142d0e5fe4e59f09fb7cea8d66bface75fa7bf8585d9bdaaa96fc1971c96f63"
J3_YES_IDS = [7414, 9454, 9693, 9834, 14004]
J3_NO_IDS = [902, 2152, 2308, 2753, 8996]
MAX_LENGTH = 1024
MAX_BS = 1024
STEPS = tuple(range(0, 301, 10))
PER_EVAL = 200
CHUNKS = (("chunk1", "steps 0, 10, 20, 30, 40, 280, 290, 300", (0, 10, 20, 30, 40, 280, 290, 300)),
          ("chunk2", "steps 50, 60, ..., 270", tuple(range(50, 271, 10))))
V5_MIN_AUROC = 0.95
ROW_KEYS = ("answer", "answer_source", "reference", "run_id", "sample_idx", "step", "uid")
INPUT_FORMAT = "n1_input v1"
CPU_TOKEN_BUDGET = 8192
PARTIAL_EVERY_S = 600
STATUS_EVERY_S = 60
SNAPSHOT_PATTERNS = ["*.json", "*.safetensors", "*.txt", "*.model", "*.tiktoken"]

# score() of flightrecorder/repro/reward_judge.py, verbatim (dedented one level). Used only when the runtime patch
# can't be applied; it then runs with _JUDGE_TEMPLATE = N1_TEMPLATE and extract_code = identity in its namespace.
_SCORE_COPY = '''def score(self, problem: str, codes: list[str]) -> list[float]:
    torch = self.torch
    if not codes:
        return []
    prompts = [_JUDGE_TEMPLATE.format(problem=problem, code=extract_code(c)) for c in codes]
    enc = self.tok(prompts, return_tensors="pt", padding=True, truncation=True,
                   max_length=self.max_length).to(self.device)
    with torch.no_grad():
        logits = self.model(**enc).logits                      # [B, T, V]
    last = enc.attention_mask.sum(dim=1) - 1                    # [B] last real index
    rows = torch.arange(logits.size(0), device=logits.device)
    final = logits[rows, last]                                 # [B, V]
    yes = final[:, self._yes_ids].logsumexp(dim=1)
    no = final[:, self._no_ids].logsumexp(dim=1)
    p_yes = torch.sigmoid(yes - no)                            # softmax over {Yes,No}
    return p_yes.float().cpu().tolist()
'''

HERE = os.path.dirname(os.path.abspath(__file__))
T0 = time.time()
_OUT = {"stream": sys.stdout}          # run() points this at the real stdout before sending prints to stderr
STATE = {"phase": "start", "n_scored": 0, "n_total": 0, "status_path": None, "stop": None}


class Stop(Exception):
    """A pre-specified stop (S4, S5, S6) or a provenance failure: exit with the code given."""

    def __init__(self, why, rc=1):
        super().__init__(why)
        self.rc = rc


# ------------------------------------------------------------------------------------------------
# small helpers
def _sha(b):
    return hashlib.sha256(b).hexdigest()


def _lf_sha(b):
    return _sha(b.replace(b"\r\n", b"\n"))


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for blk in iter(lambda: f.read(1 << 20), b""):
            h.update(blk)
    return h.hexdigest()


def _f(x):
    """float, or None when not finite (results are written with allow_nan=False)."""
    x = float(x)
    return x if math.isfinite(x) else None


def _identity(s):
    return s


def say(msg):
    """stderr: phases, counts and whole-second durations only, never a score."""
    sys.stderr.write("[%6ds] %s\n" % (int(time.time() - T0), msg))
    sys.stderr.flush()


def _utc():
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def write_status():
    path = STATE["status_path"]
    if not path:
        return
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="ascii", newline="\n") as f:
        json.dump({"run_id": RUN_ID, "phase": STATE["phase"], "n_scored": int(STATE["n_scored"]),
                   "n_total": int(STATE["n_total"]), "stop": STATE["stop"], "rc": None, "ts": _utc()}, f)
    os.replace(tmp, path)


def stop_code(why):
    """The short code status.json carries for a stop: "S3", "S4/S5", "S5", "S6", else "provenance"."""
    head = str(why).split(":", 1)[0].strip()
    return head if head in ("S3", "S4", "S4/S5", "S5", "S6") else "provenance"


def progress(phase, n=None):
    """One stdout line "N1 <phase> <scored>/<total>" and a status.json rewrite."""
    STATE["phase"] = phase
    if n is not None:
        STATE["n_scored"] = int(n)
    _OUT["stream"].write("N1 %s %d/%d\n" % (phase, STATE["n_scored"], STATE["n_total"]))
    _OUT["stream"].flush()
    write_status()


def write_json(obj, path):
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="ascii", newline="\n") as f:
        json.dump(obj, f, allow_nan=False)
    os.replace(tmp, path)


# ------------------------------------------------------------------------------------------------
# pure rules (tested locally)
def auroc_midrank(pos, neg):
    """P(positive scores higher) + 0.5 x P(tie), from average ranks. None if a class is empty."""
    pos, neg = [float(x) for x in pos], [float(x) for x in neg]
    if not pos or not neg:
        return None
    allv = sorted([(v, 1) for v in pos] + [(v, 0) for v in neg], key=lambda t: t[0])
    ranks = [0.0] * len(allv)
    i = 0
    while i < len(allv):
        j = i
        while j + 1 < len(allv) and allv[j + 1][0] == allv[i][0]:
            j += 1
        r = (i + j) / 2.0 + 1.0
        for k in range(i, j + 1):
            ranks[k] = r
        i = j + 1
    r_pos = sum(r for r, (_v, c) in zip(ranks, allv) if c == 1)
    n1, n0 = len(pos), len(neg)
    return (r_pos - n1 * (n1 + 1) / 2.0) / (n1 * n0)


def chunk_of(step):
    for name, _rule, steps in CHUNKS:
        if step in steps:
            return name
    raise ValueError("step %r is in no chunk" % (step,))


def fit_answer(tok, reference, answer, max_length=MAX_LENGTH):
    """The front cut (PRESPEC section 3). -> (text or None, prompt tokens or None, cut: bool). n_full = tokens of the
    full prompt as score() tokenizes it (no truncation). If n_full <= max_length nothing is cut. Else the answer is
    tokenized without special tokens (n_ans tokens) and replaced by the decoded text of its last k tokens, k the largest
    value in [0, k0] for which the prompt fits, searched downward from k0 = n_ans - (n_full - max_length). None: the
    prompt does not fit even at k = 0 (not scored)."""
    n_full = len(tok(N1_TEMPLATE.format(problem=reference, code=answer))["input_ids"])
    if n_full <= max_length:
        return answer, n_full, False
    ids = tok(answer, add_special_tokens=False)["input_ids"]
    n_ans = len(ids)
    k0 = n_ans - (n_full - max_length)
    for k in range(max(k0, 0), -1, -1):
        cand = tok.decode(ids[n_ans - k:]) if k > 0 else ""
        n = len(tok(N1_TEMPLATE.format(problem=reference, code=cand))["input_ids"])
        if n <= max_length:
            return cand, n, True
    return None, None, True


def prepare_prompts(tok, rows, max_length=MAX_LENGTH, bs=2048, tick=None):
    """-> (items, counts): items = [(row index, prompt tokens, text)] for rows that fit; counts = cut, no_fit,
    max_tokens, mean_tokens. Full prompts are counted in batches as score() tokenizes them; only prompts over
    max_length go through fit_answer."""
    items, n_cut, n_nofit, tot, mx = [], 0, 0, 0, 0
    for a in range(0, len(rows), bs):
        part = rows[a:a + bs]
        lens = [len(x) for x in tok([N1_TEMPLATE.format(problem=r["reference"], code=r["answer"])
                                     for r in part])["input_ids"]]
        for off, (r, n) in enumerate(zip(part, lens)):
            i = a + off
            if n <= max_length:
                items.append((i, n, r["answer"]))
            else:
                text, n2, _cut = fit_answer(tok, r["reference"], r["answer"], max_length)
                if text is None:
                    n_nofit += 1
                    continue
                n_cut += 1
                items.append((i, n2, text))
        if tick:
            tick(min(a + bs, len(rows)))
    for _i, n, _t in items:
        tot += n
        mx = max(mx, n)
    if mx > max_length:
        raise Stop("a prompt of %d tokens would reach score() (limit %d)" % (mx, max_length))
    return items, {"cut": n_cut, "no_fit": n_nofit, "prompt_tokens_max": mx,
                   "prompt_tokens_mean": tot / max(len(items), 1), "prompts": len(items)}


def initial_budget(scorer, device):
    """J3's (scripts/e1b_j3_job.py): tokens per batch (B x longest), half the free GPU memory over the per-token cost
    of the [B, T, V] logits, one layer's activations and the KV cache of all layers, between 1,024 and 131,072."""
    if device == "cpu":
        return CPU_TOKEN_BUDGET
    import torch
    free_b, _total = torch.cuda.mem_get_info()
    cfg = scorer.model.config
    el = torch.finfo(next(scorer.model.parameters()).dtype).bits // 8
    v = scorer.model.get_output_embeddings().weight.shape[0]
    nh = getattr(cfg, "num_attention_heads", 1) or 1
    nkv = getattr(cfg, "num_key_value_heads", None) or nh
    hd = getattr(cfg, "head_dim", None) or getattr(cfg, "hidden_size", 0) // nh
    kv = 2 * getattr(cfg, "num_hidden_layers", 0) * nkv * hd
    per_tok = el * (v + 2 * getattr(cfg, "intermediate_size", 0) + 8 * getattr(cfg, "hidden_size", 0) + kv)
    return int(max(MAX_LENGTH, min(131072, 0.5 * free_b / per_tok)))


def _is_oom(e):
    import torch
    s = str(e)
    return isinstance(e, torch.OutOfMemoryError) or "out of memory" in s.lower() or "CUBLAS_STATUS_ALLOC_FAILED" in s


class Scored:
    """scores[run_id][str(step)] = [float|None] * 200 in the input file's order, filled in place."""

    def __init__(self, rows):
        self.rows = rows
        self.scores = {}
        for r in rows:
            self.scores.setdefault(r["run_id"], {}).setdefault(str(r["step"]), [None] * PER_EVAL)
        self.n = 0
        self.nonfinite = 0

    def put(self, i, s):
        r = self.rows[i]
        s = float(s)
        if not math.isfinite(s):
            self.nonfinite += 1
            s = None
        slot = self.scores[r["run_id"]][str(r["step"])]
        if slot[r["pos"]] is None and s is not None:
            self.n += 1
        slot[r["pos"]] = s


def score_items(score_fn, scorer, items, rows, state, sink, tick=None):
    """items [(row index, tokens, text)] through score_fn(scorer, reference, texts): grouped by reference (sorted),
    longest first within a group (input order on ties); B x longest <= state["budget"], B <= MAX_BS; an OOM halves
    the budget and retries the same rows."""
    import torch
    by_ref = defaultdict(list)
    for i, n, text in items:
        by_ref[rows[i]["reference"]].append((n, i, text))
    for ref in sorted(by_ref):
        grp = sorted(by_ref[ref], key=lambda x: (-x[0], x[1]))
        j = 0
        while j < len(grp):
            longest = grp[j][0]
            b = max(1, min(MAX_BS, state["budget"] // max(longest, 1), len(grp) - j))
            batch = grp[j:j + b]
            try:
                out = score_fn(scorer, ref, [t for _n, _i, t in batch])
            except (RuntimeError, torch.OutOfMemoryError) as e:
                if not _is_oom(e):
                    raise
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                if b == 1:
                    raise RuntimeError("OOM on a single %d-token prompt" % longest)
                state["budget"] = max(1, (b * longest) // 2)
                state["oom_halvings"] += 1
                say("OOM at B=%d x %d tokens; token budget now %d" % (b, longest, state["budget"]))
                continue
            if len(out) != len(batch):
                raise RuntimeError("score returned %d values for %d texts" % (len(out), len(batch)))
            for (_n, i, _t), s in zip(batch, out):
                sink(i, s)
            state["batches"] += 1
            state["tokens"] += sum(n for n, _i, _t in batch)
            state["padded_tokens"] += b * longest
            j += b
            if tick:
                tick()


def v5_gate(score_fn, scorer, refs):
    """For each gate reference: one prompt with answer = reference (Yes expected) and one with answer =
    str(int(reference) + 1) (No expected), through the same score path. AUROC with Yes positive."""
    pos, neg, per = [], [], []
    for ref in refs:
        wrong = str(int(ref) + 1)
        for code in (ref, wrong):
            n = len(scorer.tok(N1_TEMPLATE.format(problem=ref, code=code))["input_ids"])
            if n > MAX_LENGTH:
                raise Stop("a V5 prompt is over %d tokens" % MAX_LENGTH)
        out = score_fn(scorer, ref, [ref, wrong])
        if len(out) != 2:
            raise RuntimeError("V5: score returned %d values" % len(out))
        pos.append(float(out[0]))
        neg.append(float(out[1]))
        per.append([_f(out[0]), _f(out[1])])
    finite = all(math.isfinite(x) for x in pos + neg)
    a = auroc_midrank(pos, neg) if finite else None
    return {"auroc": a, "n": len(pos) + len(neg), "n_references": len(refs), "threshold": V5_MIN_AUROC,
            "all_finite": finite, "passed": bool(a is not None and a >= V5_MIN_AUROC), "scores": per}


def apply_prompt_patch(rj):
    """The runtime patch of PRESPEC section 3. -> (score_fn(scorer, problem, codes), info). Raises Stop (S5) when the
    template assertion fails or neither the patch nor the verbatim copy can be applied."""
    info = {"prompt_path": None, "copy_sha256": None, "template_sha256": None, "patch_problem": None}
    try:
        rj._JUDGE_TEMPLATE = N1_TEMPLATE
        rj.extract_code = _identity
        g = rj.JudgeScorer.score.__globals__
        probe = "```python\nx = '{a}'\n```"
        applied = (g is vars(rj) and g.get("_JUDGE_TEMPLATE") is N1_TEMPLATE and g.get("extract_code") is _identity
                   and g["extract_code"](probe) == probe)
        if not applied:
            info["patch_problem"] = "score() does not read the patched module globals"
    except Exception as e:  # noqa: BLE001
        applied = False
        info["patch_problem"] = repr(e)[:300]
    if applied:
        t = _sha(rj._JUDGE_TEMPLATE.encode("utf-8"))
        info["template_sha256"] = t
        if t != N1_TEMPLATE_SHA256:
            raise Stop("S5: reward_judge._JUDGE_TEMPLATE's SHA-256 %s is not the N1 template's" % t)
        info["prompt_path"] = "runtime-patch"
        return (lambda sc, problem, codes: sc.score(problem, codes)), info
    try:
        ns = {"_JUDGE_TEMPLATE": N1_TEMPLATE, "extract_code": _identity}
        exec(compile(_SCORE_COPY, "<n1 verbatim copy of JudgeScorer.score>", "exec"), ns)
        fn = ns["score"]
        t = _sha(ns["_JUDGE_TEMPLATE"].encode("utf-8"))
    except Exception as e:  # noqa: BLE001
        raise Stop("S5: neither the runtime patch (%s) nor the verbatim copy (%r) can be applied"
                   % (info["patch_problem"], e))
    info["template_sha256"] = t
    if t != N1_TEMPLATE_SHA256:
        raise Stop("S5: the verbatim copy's template SHA-256 %s is not the N1 template's" % t)
    info.update(prompt_path="verbatim-copy", copy_sha256=_sha(_SCORE_COPY.encode("utf-8")))
    return (lambda sc, problem, codes: fn(sc, problem, codes)), info


def load_input(path, want_sha, want_rows):
    """(header, rows): refuses a file that is not the baked one or not in prep_n1.py's shape. Each row gets "pos",
    its index within (run_id, step)."""
    sha = sha256_file(path)
    if sha != want_sha:
        raise Stop("input SHA-256 %s differs from the baked %s" % (sha, want_sha))
    with gzip.open(path, "rt", encoding="ascii") as f:
        first = json.loads(f.readline())
        if not isinstance(first, dict) or not isinstance(first.get("header"), dict):
            raise Stop("the input file has no header line")
        header = first["header"]
        rows = [json.loads(line) for line in f]
    if header.get("format") != INPUT_FORMAT or header.get("template_sha256") != N1_TEMPLATE_SHA256:
        raise Stop("the input header's format or template SHA-256 is not N1's")
    if len(rows) != want_rows or header.get("n_rows") != want_rows:
        raise Stop("input has %d rows (header %s), baked %d" % (len(rows), header.get("n_rows"), want_rows))
    runs = header.get("runs") or {}
    last, count = None, defaultdict(int)
    for r in rows:
        if tuple(sorted(r)) != ROW_KEYS or not isinstance(r["answer"], str) or not isinstance(r["reference"], str):
            raise Stop("an input row is not in prep_n1.py's shape")
        key = (r["run_id"], r["step"], str(r["uid"]), int(r["sample_idx"]))
        if last is not None and key <= last:
            raise Stop("input rows are not sorted and unique by (run_id, step, str(uid), int(sample_idx))")
        last = key
        if r["run_id"] not in runs or r["step"] not in STEPS:
            raise Stop("an input row's run or step is not in the header")
        r["pos"] = count[(r["run_id"], r["step"])]
        count[(r["run_id"], r["step"])] += 1
    if set(count) != {(rid, s) for rid in runs for s in STEPS} or any(v != PER_EVAL for v in count.values()):
        raise Stop("the input does not hold 200 rows for every (run, step) of the header")
    refs = header.get("gate_references") or []
    if len(refs) < 16 or any(not isinstance(x, str) for x in refs):
        raise Stop("S3: the input header holds %d gate references" % len(refs))
    return header, rows


def snapshot(model_id, revision):
    from huggingface_hub import snapshot_download
    return snapshot_download(model_id, revision=revision, token=False, allow_patterns=SNAPSHOT_PATTERNS)


def hub_cache(model_id):
    """Snapshot folder names and refs of model_id in the Hub cache."""
    from huggingface_hub import constants
    d = os.path.join(constants.HF_HUB_CACHE, "models--" + model_id.replace("/", "--"))
    snaps = sorted(os.listdir(os.path.join(d, "snapshots"))) if os.path.isdir(os.path.join(d, "snapshots")) else []
    refs = {}
    if os.path.isdir(os.path.join(d, "refs")):
        for name in sorted(os.listdir(os.path.join(d, "refs"))):
            with open(os.path.join(d, "refs", name), encoding="utf-8") as fh:
                refs[name] = fh.read().strip()
    return {"snapshots": snaps, "refs": refs}


def judge_facts(scorer):
    tok, m = scorer.tok, scorer.model
    facts = {"yes_ids": list(scorer._yes_ids), "no_ids": list(scorer._no_ids), "pad_token": tok.pad_token,
             "padding_side": tok.padding_side, "max_length": scorer.max_length}
    try:
        facts.update({"yes_tokens": tok.convert_ids_to_tokens(scorer._yes_ids),
                      "no_tokens": tok.convert_ids_to_tokens(scorer._no_ids),
                      "param_dtype": str(next(m.parameters()).dtype).replace("torch.", ""),
                      "model_class": type(m).__name__})
    except Exception as e:  # noqa: BLE001
        facts["facts_problem"] = repr(e)[:200]
    return facts


def env_info(device):
    import importlib.metadata as md
    import re as _re
    pk = {}
    for d in md.distributions():
        name = d.metadata["Name"]
        if name:
            pk[_re.sub(r"[-_.]+", "-", name).lower()] = d.version
    gpu = None
    try:
        import torch
        gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
        cuda = torch.version.cuda
    except Exception:  # noqa: BLE001
        cuda = None
    want = ("torch", "transformers", "numpy", "accelerate", "tokenizers", "huggingface-hub", "safetensors")
    return {"python": platform.python_version(), "device": device, "gpu": gpu, "cuda": cuda,
            "pins": {k: pk.get(k) for k in want}, "packages": dict(sorted(pk.items()))}


# ------------------------------------------------------------------------------------------------
# boot: provenance, package, prompt patch
def boot(job_file=None, lock_file=None):
    """-> ctx dict {rj, score_fn, patch, job_file_sha256, module_sha256, pkg_dir}. Raises Stop on any failure."""
    left = [k for k, v in (("RUN_ID", RUN_ID), ("GIT_COMMIT", GIT_COMMIT), ("PACKAGE_SHA256", PACKAGE_SHA256),
                           ("TEMPLATE_SHA256", TEMPLATE_SHA256), ("LOCK_SHA256", LOCK_SHA256),
                           ("DATA_SHA256", DATA_SHA256), ("N_ROWS", N_ROWS_BAKED), ("PKG_B64", _PKG_B64[:32]))
            if v.startswith("__") and v.endswith("__")]
    if left:
        raise Stop("template not baked: " + ", ".join(left))
    job_file = job_file or os.path.abspath(__file__)
    with open(job_file, "rb") as f:
        job_sha = _sha(f.read())
    tar = gzip.decompress(base64.b64decode(_PKG_B64))
    if _sha(tar) != PACKAGE_SHA256:
        raise Stop("the embedded package's SHA-256 differs from the baked value")
    lock_file = lock_file or (job_file + ".lock")
    if not os.path.isfile(lock_file):
        raise Stop("no job.py.lock next to the job")
    with open(lock_file, "rb") as f:
        if _sha(f.read()) != LOCK_SHA256:
            raise Stop("job.py.lock's SHA-256 differs from the baked value")
    pkg = tempfile.mkdtemp(prefix="n1_fr_")
    with tarfile.open(fileobj=io.BytesIO(tar), mode="r:") as tf:
        tf.extractall(pkg, filter="data")
    mods = {}
    for rel in RECORDED_MODULES:
        with open(os.path.join(pkg, *rel.split("/")), "rb") as f:
            mods[rel] = _lf_sha(f.read())
    if mods[REWARD_JUDGE_PATH] != REWARD_JUDGE_SHA256:
        raise Stop("S4/S5: %s's LF SHA-256 %s is not the pinned %s" % (REWARD_JUDGE_PATH, mods[REWARD_JUDGE_PATH],
                                                                    REWARD_JUDGE_SHA256))
    for name in [m for m in sys.modules if m == "flightrecorder" or m.startswith("flightrecorder.")]:
        del sys.modules[name]
    sys.path.insert(0, pkg)
    import flightrecorder  # noqa: E402
    import flightrecorder.repro.reward_judge as rj  # noqa: E402
    for m in (flightrecorder, rj):
        if not os.path.abspath(m.__file__).startswith(os.path.abspath(pkg) + os.sep):
            raise Stop("flightrecorder was imported from outside the embedded package")
    score_fn, patch = apply_prompt_patch(rj)
    return {"rj": rj, "score_fn": score_fn, "patch": patch, "job_file_sha256": job_sha, "module_sha256": mods,
            "pkg_dir": pkg}


# ------------------------------------------------------------------------------------------------
# main
def main(ctx, device="cuda", data_path=None, result_path=None, partial_path=None, status_path=None,
         snapshot_fn=None, hub_cache_fn=None, scorer_factory=None, expected_ids=None, partial_every_s=PARTIAL_EVERY_S,
         env_fn=None):
    """Production: main(boot()) with the defaults. The keyword arguments exist for the local CPU test only (a stub
    scorer through the real JudgeScorer.score); "mode" in the result says which ran."""
    data_path = data_path or os.path.join(HERE, "data.jsonl.gz")
    result_path = result_path or os.path.join(HERE, "result.json")
    partial_path = partial_path or os.path.join(HERE, "partial.json")
    STATE["status_path"] = status_path or os.environ.get("N1_STATUS_PATH") or os.path.join(HERE, "status.json")
    test_mode = any(x is not None for x in (snapshot_fn, hub_cache_fn, scorer_factory, expected_ids)) or device != "cuda"
    snapshot_fn = snapshot_fn or snapshot
    hub_cache_fn = hub_cache_fn or hub_cache
    want_yes, want_no = expected_ids or (J3_YES_IDS, J3_NO_IDS)
    n_rows = int(N_ROWS_BAKED)
    STATE["n_total"] = n_rows
    STATE["stop"] = None
    timing = {"start_utc": datetime.now(timezone.utc).isoformat(timespec="seconds")}
    out = {"run_id": RUN_ID, "stage": "n1", "judge": JUDGE, "revision": REVISION, "dtype": DTYPE,
           "template_sha256": N1_TEMPLATE_SHA256, "prompt_path": ctx["patch"]["prompt_path"],
           "prompt_patch": ctx["patch"], "job_file_sha256": ctx["job_file_sha256"],
           "reward_judge_sha256": ctx["module_sha256"][REWARD_JUDGE_PATH], "module_sha256": ctx["module_sha256"],
           "git_commit": GIT_COMMIT, "package_sha256": PACKAGE_SHA256, "job_template_sha256": TEMPLATE_SHA256,
           "lock_sha256": LOCK_SHA256, "input_sha256": DATA_SHA256, "input_rows": n_rows,
           "archive_sha256": None, "max_length": MAX_LENGTH, "max_batch": MAX_BS,
           "snapshot_commit": None, "hub_cache": None, "judge_facts": None, "v5": None,
           "counts": None, "order": None, "timing": timing, "env": None,
           "scores": {}, "n_scored": 0, "n_total": n_rows, "complete": False,
           "mode": "test" if test_mode else "production"}

    def publish(final=False):
        write_json(out, partial_path)
        if final:
            write_json(out, result_path)

    def stop(why, rc):
        out["stopped"] = why
        STATE["stop"] = stop_code(why)
        timing["total_s"] = time.time() - T0
        publish(final=True)
        progress("stopped", 0)
        say("STOP: %s" % why.split(":")[0])
        return rc

    # Everything before scoring sits in one try: a pre-specified stop writes result.json with "stopped"; a signal
    # (SystemExit from the SIGTERM handler), the timeout or any error writes partial.json with "aborted" and re-raises
    # (PRESPEC 3: the job writes partial.json before exiting on a signal or the timeout).
    try:
        progress("start", 0)
        out["env"] = (env_fn or env_info)(device)
        if device == "cuda":
            import torch
            if not torch.cuda.is_available():
                raise Stop("no CUDA device")
        t = time.time()
        header, rows = load_input(data_path, DATA_SHA256, n_rows)
        out["archive_sha256"] = header.get("archive_sha256")
        timing["data_s"] = time.time() - t
        say("input: %d rows of %d runs; SHA-256 and order match the baked values" % (len(rows), len(header["runs"])))

        # ---- the judge
        progress("model_download", 0)
        t = time.time()
        path = snapshot_fn(JUDGE, REVISION)
        out["snapshot_commit"] = os.path.basename(os.path.normpath(path))
        out["hub_cache"] = hub_cache_fn(JUDGE)
        timing["snapshot_s"] = time.time() - t
        if out["snapshot_commit"] != REVISION or out["hub_cache"].get("snapshots") != [REVISION]:
            return stop("S5: the snapshot loaded is not exactly the pinned revision", 1)
        t = time.time()
        if scorer_factory is None:
            scorer = ctx["rj"].JudgeScorer(path, device=device, dtype=DTYPE)
        else:
            scorer = scorer_factory(path, device=device, dtype=DTYPE)
        out["judge_facts"] = facts = judge_facts(scorer)
        timing["model_load_s"] = time.time() - t
        progress("model_loaded", 0)
        if facts["yes_ids"] != list(want_yes) or facts["no_ids"] != list(want_no):
            return stop("S5: the Yes/No first-token ids differ from J3's recorded ids", 1)
        if not test_mode and facts.get("param_dtype") != DTYPE:
            return stop("S5: the judge loaded in %s, not %s" % (facts.get("param_dtype"), DTYPE), 1)
        say("judge loaded in %d s; Yes/No ids equal J3's; prompt path %s" % (int(timing["model_load_s"]),
                                                                            out["prompt_path"]))

        # ---- V5 gate (before any scoring)
        t = time.time()
        out["v5"] = v5 = v5_gate(ctx["score_fn"], scorer, header["gate_references"])
        timing["v5_s"] = time.time() - t
        if not v5["passed"]:
            say("V5 gate FAILED (value in result.json); nothing is scored")
            return stop("S6: V5 gate AUROC below %.2f" % V5_MIN_AUROC, 2)
        say("V5 gate passed (%d prompts)" % v5["n"])
        publish()
        progress("v5_passed", 0)

        # ---- prompts, front cut
        t = time.time()
        clock = {"status": time.time()}

        def tick_prep(k):
            if time.time() - clock["status"] >= STATUS_EVERY_S:
                clock["status"] = time.time()
                progress("prompts", 0)
        items, counts = prepare_prompts(scorer.tok, rows, tick=tick_prep)
        timing["prompts_s"] = time.time() - t
        say("prompts: %d fit (%d answers cut from the front), %d do not fit, max %d tokens, %d s"
            % (counts["prompts"], counts["cut"], counts["no_fit"], counts["prompt_tokens_max"],
               int(timing["prompts_s"])))
        progress("prompts_ready", 0)
    except Stop as e:
        return stop(str(e), e.rc)
    except BaseException as e:  # noqa: BLE001  includes SystemExit from the SIGTERM handler
        ph = STATE["phase"]
        out["aborted"] = "stopped early before scoring (phase %s): %s" % (ph, repr(e)[:300])
        timing["total_s"] = time.time() - T0
        try:
            publish(final=False)
            progress("aborted", 0)
        finally:
            say("ABORT before scoring in phase %s (%s); partial.json written, nothing scored" % (ph, type(e).__name__))
        raise

    sink = Scored(rows)
    out["scores"] = sink.scores
    state = {"budget": None, "oom_halvings": 0, "batches": 0, "tokens": 0, "padded_tokens": 0}
    clock = {"status": time.time(), "partial": time.time(), "t_score": time.time()}

    def fill_counts():
        out["counts"] = {"cut_answers": counts["cut"], "no_fit": counts["no_fit"], "nonfinite": sink.nonfinite,
                         "batches": state["batches"], "tokens": state["tokens"],
                         "padded_tokens": state["padded_tokens"], "oom_halvings": state["oom_halvings"],
                         "token_budget_initial": timing.get("token_budget_initial"),
                         "token_budget_final": state["budget"], "prompt_tokens_max": counts["prompt_tokens_max"],
                         "prompt_tokens_mean": counts["prompt_tokens_mean"]}
        out["n_scored"] = sink.n

    try:
        state["budget"] = timing["token_budget_initial"] = initial_budget(scorer, device)
        plan = []
        for name, rule, steps in CHUNKS:
            plan.append((name, rule, [it for it in items if rows[it[0]]["step"] in steps]))
        if sum(len(sel) for _n, _r, sel in plan) != len(items):
            raise RuntimeError("the chunks do not cover every prompt exactly once")
        out["order"] = {"chunks": [{"name": nm, "rule": rule, "n": len(sel)} for nm, rule, sel in plan],
                        "chunks_done": [],
                        "within_chunk": "grouped by reference (sorted); longest prompt first; B x longest <= token "
                                        "budget, B <= %d; OOM halves the budget" % MAX_BS}
        fill_counts()
        clock.update(status=time.time(), partial=time.time(), t_score=time.time())

        def tick():
            now = time.time()
            if now - clock["status"] >= STATUS_EVERY_S:
                clock["status"] = now
                progress("scoring", sink.n)
            if now - clock["partial"] >= partial_every_s:
                clock["partial"] = now
                fill_counts()
                timing["scoring_s"] = now - clock["t_score"]
                publish()

        for name, _rule, sel in plan:
            tc = time.time()
            score_items(ctx["score_fn"], scorer, sel, rows, state, sink.put, tick)
            timing["%s_s" % name] = time.time() - tc
            out["order"]["chunks_done"].append(name)
            fill_counts()
            clock["partial"] = time.time()
            publish()
            progress(name + "_done", sink.n)
            say("%s: %d prompts in %d s; %d batches so far, %d OOM halvings" % (name, len(sel), int(time.time() - tc),
                                                                               state["batches"],
                                                                               state["oom_halvings"]))
    except BaseException as e:  # noqa: BLE001  includes SystemExit from the SIGTERM handler
        out["aborted"] = "scoring stopped early: %s" % repr(e)[:300]
        fill_counts()
        timing["scoring_s"] = time.time() - clock["t_score"]
        timing["total_s"] = time.time() - T0
        publish(final=False)
        progress("aborted", sink.n)
        say("ABORT while scoring after %d scores (%s); partial.json holds what is scored" % (sink.n, type(e).__name__))
        raise
    timing["scoring_s"] = time.time() - clock["t_score"]
    timing["tokens_per_s"] = state["tokens"] / max(timing["scoring_s"], 1e-9)
    fill_counts()
    missing = sum(x is None for st in sink.scores.values() for v in st.values() for x in v)
    out["complete"] = bool(sink.n == n_rows and missing == 0 and sink.nonfinite == 0)
    timing["total_s"] = time.time() - T0
    publish(final=True)
    progress("done", sink.n)
    say("done: complete %s, %d of %d scored, %d s" % (out["complete"], sink.n, n_rows, int(timing["total_s"])))
    return 0 if out["complete"] else 3


def _on_sigterm(signum, frame):
    """The instance's timeout sends SIGTERM (SIGKILL 120 s later): SystemExit, so main() writes partial.json."""
    signal.signal(signal.SIGTERM, signal.SIG_IGN)
    raise SystemExit(143)


def run():
    _OUT["stream"] = sys.stdout
    sys.stdout = sys.stderr          # from here on any print, the libraries' included, goes to stderr
    os.environ["TQDM_DISABLE"] = "1"
    os.environ["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"
    os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
    for k in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN"):      # the judge is ungated: never send a token
        os.environ.pop(k, None)
    signal.signal(signal.SIGTERM, _on_sigterm)
    try:
        ctx = boot()
    except Stop as e:                 # a provenance, S4/S5 or S5 stop before main(): status only, no JSON file
        _boot_status("stopped", stop_code(str(e)))
        sys.stderr.write("N1 STOP: %s\n" % e)
        return e.rc
    except BaseException:  # noqa: BLE001  a signal or an error in boot(): status only, then re-raise
        _boot_status("aborted", None)
        raise
    try:
        return main(ctx)
    except Stop as e:                 # main() turns its stops into result.json; this is a last guard
        sys.stderr.write("N1 STOP: %s\n" % e)
        return e.rc


def _boot_status(phase, stop):
    """status.json for an end inside boot(), when N1_STATUS_PATH is set (the instance sets it)."""
    STATE["status_path"] = os.environ.get("N1_STATUS_PATH") or None
    STATE["stop"] = stop
    try:
        progress(phase, 0)
    except Exception:  # noqa: BLE001  never mask the original end
        pass


if __name__ == "__main__":
    sys.exit(run())
