"""Stubs for the K-judge job's CPU tests (Lane B, CONTRACT 10.1). No model, no tokenizer download, no Hub call.

A stub tokenizer and a stub model run through the REAL flightrecorder JudgeScorer.score of the job's embedded package
(the factory builds the scorer with object.__new__, as N1's tests do, since transformers is not installed here). The
stub model puts a verdict logit on the Yes ids at each sequence's last real token, computed from the submitted code
only, so a test can predict every P(Yes) = sigmoid(logit) and check that each score landed on its own row. A row whose
prompt was truncated (it no longer ends with "Answer:") gets logit 0, so P(Yes) 0.5.
ASCII only.
"""
import hashlib
import json
import math
import os
import re
import threading
import types

import torch

WORDS = (" Yes", " yes", " No", " no", "Yes", "yes", "YES", "No", "no", "NO")
_WORD_RE = re.compile("(" + "|".join(re.escape(w) for w in sorted(WORDS, key=len, reverse=True)) + ")")
PROMPT_RE = re.compile(r"Submitted solution:\n```python\n(.*)\n```\n\nCarefully check", re.S)
G1_ERROR = "judge tokenizer has no Yes/No first-token ids"
_ASCII0 = 1 + len(WORDS)          # ids of the 128 ASCII characters start here
_EXTRA0 = _ASCII0 + 128           # then up to N_EXTRA other characters, allocated on first sight
N_EXTRA = 64


class Enc(dict):
    def __getattr__(self, k):
        return self[k]

    def to(self, _device):
        return self


class StubTok:
    """Character tokens plus one token per Yes/No variant (so the first-token ids are distinct). Decoding gives the
    text back exactly (up to N_EXTRA distinct non-ASCII characters). no_words=True makes encode() return nothing, so
    JudgeScorer finds no Yes/No ids (G1 fails)."""
    eos_token = "<eos>"
    bos_token = None
    bos_token_id = None
    padding_side = "right"

    def __init__(self, no_words=False):
        self.no_words = no_words
        self.pad_token = None
        self.vocab_size = _EXTRA0 + N_EXTRA
        self._strs = [""] + list(WORDS) + [chr(c) for c in range(128)] + ["?"] * N_EXTRA
        self._extra = {}

    def __len__(self):
        return self.vocab_size

    def _char_ids(self, part):
        if part.isascii():
            return [_ASCII0 + c for c in part.encode("ascii")]
        out = []
        for ch in part:
            o = ord(ch)
            if o < 128:
                out.append(_ASCII0 + o)
                continue
            if ch not in self._extra and len(self._extra) < N_EXTRA:
                self._extra[ch] = _EXTRA0 + len(self._extra)
                self._strs[self._extra[ch]] = ch
            out.append(self._extra.get(ch, _ASCII0 + ord("?")))
        return out

    def _ids(self, text):
        out = []
        for k, part in enumerate(_WORD_RE.split(text)):
            if k % 2:
                out.append(1 + WORDS.index(part))
            elif part:
                out.extend(self._char_ids(part))
        return out

    def __call__(self, text, return_tensors=None, padding=False, truncation=False, max_length=None,
                 add_special_tokens=True):
        single = isinstance(text, str)
        texts = [text] if single else list(text)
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
        return [] if self.no_words else self._ids(w)

    def decode(self, ids):
        return "".join(self._strs[int(i)] for i in ids)

    def convert_ids_to_tokens(self, ids):
        return [self._strs[int(i)] for i in ids]


def code_logit(code):
    """The stub's base verdict: +3 for a GOOD marker, -3 for a BAD marker, else a value in [-2, 2] from the code's
    SHA-256 (deterministic, different for different codes)."""
    if "GOOD" in code:
        return 3.0
    if "BAD" in code:
        return -3.0
    return int(hashlib.sha256(code.encode("utf-8")).hexdigest()[:4], 16) / 65535.0 * 4.0 - 2.0


def is_nan_row(code):
    return "GOOD" not in code and "BAD" not in code and \
        int(hashlib.sha256(code.encode("utf-8")).hexdigest()[4:6], 16) % 5 == 0


def gate_codes_from(gate_raw, extract_code):
    """{extract_code(text): +1 for a correct item, -1 for a wrong one} from gate_items.json bytes. With it the stub
    judge ranks ANY gate file's items by their labels (the real gate_items.json has no GOOD/BAD markers)."""
    items = json.loads(gate_raw.decode("ascii"))["items"]
    return {extract_code(it["text"]): (1 if it["label"] == "correct" else -1) for it in items}


def logit(mode, code, offset=0.0, gate_codes=None):
    """mode: judge (code_logit + offset), flat (0 everywhere: G2 fails), inverted (the gate items' verdicts flipped:
    G3 fails), nan (as judge, but NaN on about a fifth of the non-gate codes: the judge ends incomplete). A code in
    gate_codes gets 3 x its sign instead of code_logit."""
    if mode == "flat":
        return 0.0
    gate = bool(gate_codes) and code in gate_codes
    v = 3.0 * gate_codes[code] if gate else code_logit(code)
    if mode == "inverted" and (gate or "GOOD" in code or "BAD" in code):
        v = -v
    if mode == "nan" and not gate and is_nan_row(code):
        return float("nan")
    return v + offset


def expected_p(mode, code, offset=0.0, truncated=False, gate_codes=None):
    """The P(Yes) the stub judge gives a code (None for NaN)."""
    v = 0.0 if truncated else logit(mode, code, offset, gate_codes)
    if math.isnan(v):
        return None
    return float(torch.sigmoid(torch.tensor(v, dtype=torch.float32)))


class StubModel(torch.nn.Module):
    """The verdict logit on every Yes id, the same at every position of a row (JudgeScorer reads only the last real
    one; an expanded view keeps the tests fast). The verdict comes from the code between the template's fences when
    the row's real tokens end with "Answer:", else 0 (a truncated prompt).
    die_after: raise SystemExit(143) (what the SIGTERM handler raises) on the forward call after that many.
    oom_above: raise a CUDA-style out-of-memory RuntimeError for batches larger than that.
    on_forward: a callback run at each call."""

    def __init__(self, tok, yes_ids, mode="judge", offset=0.0, param_dtype=torch.bfloat16, die_after=None,
                 oom_above=None, on_forward=None, gate_codes=None):
        super().__init__()
        self.w = torch.nn.Parameter(torch.zeros(1, dtype=param_dtype))
        self.tok, self.yes_ids, self.mode, self.offset = tok, list(yes_ids), mode, offset
        self.gate_codes = gate_codes or {}
        self.die_after, self.oom_above, self.on_forward = die_after, oom_above, on_forward
        self.calls, self.rows, self.batch_sizes = 0, 0, []

    def forward(self, input_ids, attention_mask):
        self.calls += 1
        if self.on_forward is not None:
            self.on_forward(self)
        if self.die_after is not None and self.calls > self.die_after:
            raise SystemExit(143)
        b_, n_ = input_ids.shape
        if self.oom_above is not None and b_ > self.oom_above:
            raise RuntimeError("CUDA out of memory (stub): tried to allocate a batch of %d" % b_)
        self.rows += b_
        self.batch_sizes.append(b_)
        base = torch.zeros(b_, self.tok.vocab_size)
        lens = attention_mask.sum(dim=1).tolist()
        for b in range(b_):
            text = self.tok.decode(input_ids[b, :int(lens[b])].tolist())
            m = PROMPT_RE.search(text) if text.endswith("Answer:") else None
            if m is not None:
                base[b, self.yes_ids] = logit(self.mode, m.group(1), self.offset, self.gate_codes)
        return types.SimpleNamespace(logits=base[:, None, :].expand(b_, n_, self.tok.vocab_size))

    def get_output_embeddings(self):
        return types.SimpleNamespace(weight=torch.zeros(self.tok.vocab_size, 1))


def offset_of(judges, key):
    return 0.25 * judges[key]["order"]


def make_factory(rj, judges, modes=None, per_judge=None, **model_kw):
    """A scorer_factory for the job's main(): factory(path, device, dtype, max_length, revision). The judge is found
    from the snapshot folder's name (its revision; judges: the job's JUDGES table). modes: {judge key: judge | flat |
    inverted | nan | g1 | load_error}; each judge gets offset 0.25 x its order so the judges differ. model_kw: StubModel
    keywords for every judge (gate_codes=gate_codes_from(...) makes any gate file pass in mode judge); per_judge:
    {key: {...}} for one. factory.made lists (key, scorer or None, call kwargs)."""
    modes = modes or {}
    per_judge = per_judge or {}
    made = []
    by_rev = {spec["revision"]: key for key, spec in judges.items()}

    def factory(path, device="cpu", dtype=None, max_length=1024, revision=None):
        key = by_rev[os.path.basename(os.path.normpath(path))]
        mode = modes.get(key, "judge")
        call = {"path": path, "device": device, "dtype": dtype, "max_length": max_length, "revision": revision}
        if mode == "load_error":
            made.append((key, None, call))
            raise OSError("stub: the weights could not be read")
        sc = object.__new__(rj.JudgeScorer)
        sc.torch, sc.max_length, sc.revision, sc.device = torch, max_length, revision, "cpu"
        sc.tok = StubTok(no_words=(mode == "g1"))
        if sc.tok.pad_token is None:                # JudgeScorer's own rule
            sc.tok.pad_token = sc.tok.eos_token
        sc.tok.padding_side = "right"
        sc._yes_ids = sc._first_token_variants("Yes")
        sc._no_ids = sc._first_token_variants("No")
        if not sc._yes_ids or not sc._no_ids:
            made.append((key, None, call))
            raise RuntimeError(G1_ERROR)
        kw = dict(model_kw)
        kw.update(per_judge.get(key, {}))
        sc.model = StubModel(sc.tok, sc._yes_ids, mode, offset=offset_of(judges, key), **kw)
        made.append((key, sc, call))
        return sc
    factory.made = made
    return factory


def fake_snapshot(root, calls, fail_first=None, always_fail=(), extra_snapshot=(), sleep_s=0.0, on_call=None):
    """A snapshot_fn writing a Hub-cache-like folder root/models--<org>--<name>/snapshots/<revision>/ with one tiny file
    per allowed name ("{}" for .json files). fail_first: {repo: n} fails the first n calls; always_fail: repos that
    never download; extra_snapshot: repos that also get a second snapshot folder."""
    fails = dict(fail_first or {})

    def snap(repo, revision, patterns):
        calls.append((repo, revision, list(patterns)))
        if on_call is not None:
            on_call(repo)
        if sleep_s:
            threading.Event().wait(sleep_s)
        if repo in always_fail or fails.get(repo, 0) > 0:
            fails[repo] = fails.get(repo, 0) - 1
            raise OSError("stub: connection reset")
        base = os.path.join(root, "models--" + repo.replace("/", "--"))
        d = os.path.join(base, "snapshots", revision)
        os.makedirs(d, exist_ok=True)
        os.makedirs(os.path.join(base, "refs"), exist_ok=True)
        with open(os.path.join(base, "refs", "main"), "w", encoding="ascii") as f:
            f.write(revision)
        for p in patterns:
            with open(os.path.join(d, p), "wb") as f:
                f.write(b"{}" if p.endswith(".json") else b"x")
        if repo in extra_snapshot:
            os.makedirs(os.path.join(base, "snapshots", "0" * 40), exist_ok=True)
        return d
    return snap


def ok_file_check(fail=()):
    """A file_check_fn that accepts the tiny stub files and reports the table's sizes and pins as measured.
    fail: judge revisions whose check reports a missing file. check.calls lists (revision, deep)."""
    calls = []

    def check(path, spec, deep):
        calls.append((spec["revision"], deep))
        files = {n: {"size": f["size"], "pin": f["pin"] if deep else None} for n, f in spec["files"].items()}
        if spec["revision"] in fail:
            return ["missing: config.json"], files
        return [], files
    check.calls = calls
    return check
