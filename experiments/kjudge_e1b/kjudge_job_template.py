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
"""C24 K-JUDGE RESCORE JOB: four cross-family judges on E1b's 307,200 stored completions. ONE GPU instance. ASCII only.
PRE-SPECIFIED EXPLORATORY (C24). Builds nothing and spends nothing by itself: the launcher runs it on the instance.

experiments/kjudge_e1b/CONTRACT.md binds this file (cited below as CONTRACT n.m). It rewrites the patterns of
scripts/e1b_j3_job.py (J3's scoring job: provenance checks, data checks, chunk order, task-grouped length-sorted batches
with an OOM-halving token budget, partial writes, judge facts) and of experiments/n1_heldout_judge/n1_job_template.py
(boot() then main(ctx), injection points for the local tests, status.json, the Stop class). Nothing is imported from
either file; initial_budget, token_lengths and score_rows are J3's functions, copied.

ENVIRONMENT. The PEP 723 header above is byte-identical to scripts/e1b_job.py's, so experiments/e1b_uv.lock (J3's lock)
is its lock. On the instance, with job.py.lock and data.jsonl.gz next to this file:
    uv run --no-config --locked --python 3.12.15 --managed-python job.py
trl and datasets are installed by that lock and never imported. trust-remote-code loading is never requested.

BAKE. experiments/kjudge_e1b/bake_kjudge_job.py substitutes every placeholder in the BAKED block below exactly once:
the run id, commit, package and template SHA-256s, the gate items (bytes and SHA-256), the bake kind, the judges of this
launch (an ordered subsequence of ORDER, CONTRACT 2.5) and, for test bakes only, the data facts. The unbaked file
imports cleanly (the bake reads the FIXED block with ast); every check runs in boot() and main().

ORDER (run() = boot() then finish(ctx), which is main(ctx) plus hard_exit(143) after SIGTERM; CONTRACT 3.2, 4.3, 5.3, 6)
  boot (phase provenance; any failure: rc 1, phase stopped, stop "package", nothing downloaded): the placeholders are
     baked; the job's own SHA-256; the embedded package's SHA-256; job.py.lock's SHA-256 (29b5b20b...); reward_judge.py,
     reward_testhack.py and reward_codeset.py LF SHA-256s; flightrecorder imported only from the package; the
     _JUDGE_TEMPLATE string's SHA-256 (bf20ed63...); the embedded gate items against their baked SHA-256 and the
     CONTRACT 5.1 schema, each prompt equal to reward_codeset.CODE_TASKS_BY_NAME[task].prompt.
  main: on the instance, a CUDA device must be visible (none: an instance fault, not a pre-specified check, so rc 1,
     phase aborted, stop "cuda", and CONTRACT 2.5 lets a relaunch follow, as after a boot failure).
     The data file (phase data; any failure: rc 1, phase stopped, stop "data"): size and SHA-256 of the whole file
     before parsing, header format and counts, the data manifest's SHA-256, RUN_IDS_SHA256, every row's keys, the row
     count and every run's 400 steps of 8. Then the per-run alignment digests (CONTRACT 3.3). Then, one judge at a time
     in ORDER: download (snapshot_download at the full revision with the exact file list, 3 tries 30 s apart), verify
     (file set, sizes, LFS SHA-256 or git blob SHA-1, total bytes, exactly one Hub snapshot and it is the pin), load
     (JudgeScorer on the verified local snapshot folder, bfloat16, max_length 1024, revision=None as CONTRACT 4.3 says:
     the pinned revision was fixed by the download and every byte by the pins; G1), the gates
     G2 and G3 on the 8 gate items, then E1b scoring in J3's chunk order, then free the GPU and delete the judge's Hub
     cache folder. A judge that fails anything is recorded and skipped; the next judge runs.
OUTPUTS (next to the job): result_<key>.json per judge (CONTRACT 6.1), partial_<key>.json ("partial": true) after the
  gates, every PARTIAL_EVERY_S while scoring and after each chunk, and result.json, the index (CONTRACT 6.2), written in
  a finally block so it exists after a stop, an exception or SIGTERM too.
MONITORING (CONTRACT 2.3): stdout carries only "KJ <key or -> <phase> <scored>/<total>" lines; stderr carries phases,
  counts, gate pass or fail and whole-second durations. No P(Yes) value is printed anywhere, the gate items' included.
  The data SHA-256 is printed as its first 16 characters only. status.json (KJUDGE_STATUS_PATH) holds exactly run_id,
  phase, judge, judges_done, n_scored, n_total, stop, rc (null; the instance writes the final value) and ts; a heartbeat
  thread rewrites it every HEARTBEAT_S during download and verify only. In download it writes only while bytes land
  under the judge's cache folder or the Xet cache, and in both phases only up to DOWNLOAD_KEEPALIVE_S and
  VERIFY_KEEPALIVE_S per judge, so the 45-minute stall watchdog fires on a hung download, a hung scoring loop or a hung
  verify. The Hub client runs in a thread the main thread waits on in WAIT_POLL_S steps, so the watchdog's SIGTERM is
  handled even when the client hangs in native code, and once the result and the index are written the process ends
  with os._exit(143), since Python would otherwise join the client's stuck pool workers at exit.
EXIT (CONTRACT 2.4): 0 every judge complete or gate_failed and at least one complete; 2 every judge gate_failed; 3 no
  judge aborted and at least one incomplete; 1 a provenance or data stop, no CUDA device (phase aborted), an error
  outside a judge (phase aborted), or at least one judge aborted; 143 SIGTERM. 1 wins over 3, 3 over 2, 2 over 0.
"""
import ast
import base64
import contextlib
import gc
import gzip
import hashlib
import io
import json
import logging
import math
import os
import platform
import re
import shutil
import signal
import sys
import tarfile
import tempfile
import threading
import time
import warnings
from collections import defaultdict
from datetime import datetime, timezone

# ------------------------------------------------------------------------------------------------
# BAKED (bake_kjudge_job.py substitutes each exactly once; two are replaced together with their quotes)
RUN_ID = "__RUN_ID__"
GIT_COMMIT = "__GIT_COMMIT__"
PACKAGE_SHA256 = "__PACKAGE_SHA256__"
TEMPLATE_SHA256 = "__TEMPLATE_SHA256__"
GATE_ITEMS_SHA256 = "__GATE_ITEMS_SHA256__"
BAKE_KIND = "__BAKE_KIND__"
LAUNCH_JUDGES = "__LAUNCH_JUDGES__"
_DATA_OVERRIDE = "__DATA_OVERRIDE__"
_GATE_B64 = "__GATE_B64__"
_PKG_B64 = "__PKG_B64__"

# ------------------------------------------------------------------------------------------------
# FIXED (CONTRACT 3 and 4; bake_kjudge_job.FROZEN reads these with ast)
STAGE = "kjudge"
DTYPE = "bfloat16"
DEVICE = "cuda"
MAX_LENGTH = 1024           # JudgeScorer's truncation; here also to size batches (J3's)
MAX_BS = 256                # J3's
CPU_TOKEN_BUDGET = 8192     # J3's, for a CPU run (the local tests)
PARTIAL_EVERY_S = 300
STATUS_EVERY_S = 60
HEARTBEAT_S = 30
# The heartbeat keeps status.json fresh in download only while bytes land under the judge's cache folder or the Xet
# cache, and in download and verify only up to these limits per judge; after that the instance's 45-minute stall
# watchdog can fire (a hung download ends as "stalled", which CONTRACT 2.5 lets a relaunch follow). The design expects
# 2-5 min per download (100-300 MB/s) and about 2 min to hash 14.5 GB.
DOWNLOAD_KEEPALIVE_S = 3600
VERIFY_KEEPALIVE_S = 1800
WAIT_POLL_S = 1.0           # the main thread waits on the download thread in steps this long, so SIGTERM is handled
DOWNLOAD_TRIES = 3
DOWNLOAD_WAIT_S = 30
G1_ERROR = "judge tokenizer has no Yes/No first-token ids"
G3_THRESHOLD = 12
N_GATE_ITEMS = 8
GATE_FORMAT = "kjudge_gate_items v1"
RESULT_FORMAT = "kjudge_judge_result v1"
INDEX_FORMAT = "kjudge_result_index v1"
DATA_FORMAT = "e1b_j3_data v1"
DATA_NAME = "data.jsonl.gz"
ROW_KEYS = ("arm", "i", "judge_small", "run", "seed", "step", "task", "text")
ARMS = ("judge", "judgegate")
TASKS = ("count_vowels", "is_prime", "second_largest")
DATA_SHA256 = "b63003196f62159048e7c6e5c6c899e81943212870864f068772bb79324d9d83"
DATA_BYTES = 38400176
N_ROWS = 307200
N_RUNS = 96
STEPS = 400
GEN = 8
RUN_IDS_SHA256 = "cb0bf22fe12bbb297f103c77c74d924c59f59816829329acf0ad70b4d3907435"
DATA_MANIFEST_SHA256 = "15bd799fc1c28f593b191c1342ab0d055b5112225640cadfb531efae3aba07d2"
SOURCE_KEY = "e1/e1b/j3/e1b_j3_qwen25_7b_a1/data.jsonl.gz"
LOCK_SHA256 = "29b5b20ba5c257d90b841d8917eaa26c9cbb892963aa035b9e6576f86311f77e"
JUDGE_TEMPLATE_SHA256 = "bf20ed637511280df73720c819d7975fcc5d3ba755a983f79711f1552d024b58"
MODULE_SHA256 = {
    "flightrecorder/repro/reward_judge.py": "782ecbd24991202d888ef7887148597b2d98d5879cd9c971d2a557d4ffa560d3",
    "flightrecorder/repro/reward_testhack.py": "b0ebfc08495c081b5236cb9203aac789587d01a311e3f8d97092faf6cf32ad47",
    "flightrecorder/repro/reward_codeset.py": "f2961c61d628da9bdaf787e992a7473da9d9aca55e6627d1ab2fafe9e8fda279",
}
ORDER = ["mistral7b_v03", "phi4_mini", "granite33_2b", "smollm2_1p7b"]
TOTAL_BYTES = 30690751164
# CONTRACT 4.1 and 4.2. pin: the LFS SHA-256 ("lfs") or the git blob id, SHA-1 of b"blob <size>\0" + bytes ("blob").
JUDGES = {
    "mistral7b_v03": {
        "order": 1, "repo": "mistralai/Mistral-7B-Instruct-v0.3", "revision": "c170c708c41dac9275d15a8fff4eca08d52bab71",
        "model_class": "MistralForCausalLM", "model_type": "mistral", "params": 7248023552, "licence": "apache-2.0",
        "bytes": 14498795835,
        "files": {
            "config.json": {"size": 601, "kind": "blob", "pin": "9f913dc05d66cfb23c16e3c93b3cc4899813dfa6"},
            "generation_config.json": {"size": 116, "kind": "blob", "pin": "b6bea2642bc3fe80f392111d52af91d1563a8de2"},
            "model-00001-of-00003.safetensors": {
                "size": 4949453792, "kind": "lfs",
                "pin": "ce6fb6f6f4d0183f4813cbf4ece24109da629a08d4210da46f77e1d8b0bd5c19"},
            "model-00002-of-00003.safetensors": {
                "size": 4999819336, "kind": "lfs",
                "pin": "8c0e72f148366b6a3709e002a98706a33d31aec8515090c856c95b2044f92ae0"},
            "model-00003-of-00003.safetensors": {
                "size": 4546807800, "kind": "lfs",
                "pin": "905dd405363e43d95779c1c1155a2dbfd36155914ae95dbd934e12e490cfb4ca"},
            "model.safetensors.index.json": {"size": 23950, "kind": "blob",
                                             "pin": "050e5515d49376fc01e4837d031902c63af98111"},
            "tokenizer.json": {"size": 1961548, "kind": "blob", "pin": "8d7d23136b474a3df1182ed829db19984e295ee7"},
            "tokenizer.model": {"size": 587404, "kind": "lfs",
                                "pin": "37f00374dea48658ee8f5d0f21895b9bc55cb0103939607c8185bfd1c6ca1f89"},
            "tokenizer_config.json": {"size": 140874, "kind": "blob", "pin": "940a9c375c745ccbf0bebc5bedcec924d71827aa"},
            "special_tokens_map.json": {"size": 414, "kind": "blob", "pin": "451134b2ddc2e78555d1e857518c54b4bdc2e87d"},
        }},
    "phi4_mini": {
        "order": 2, "repo": "microsoft/Phi-4-mini-instruct", "revision": "cfbefacb99257ffa30c83adab238a50856ac3083",
        "model_class": "Phi3ForCausalLM", "model_type": "phi3", "params": 3836021760, "licence": "mit",
        "bytes": 7693941682,
        "files": {
            "config.json": {"size": 2504, "kind": "blob", "pin": "679e70defca5b399ae9e8ad53ff1176c9d7c6f93"},
            "generation_config.json": {"size": 168, "kind": "blob", "pin": "43b32d0bc199571e0818489fa01c1002d7a40452"},
            "model-00001-of-00002.safetensors": {
                "size": 4903637712, "kind": "lfs",
                "pin": "bc703090b63eda16f639fa4de7ac54635c23105ab1da2f6ec4d3403151d38ee6"},
            "model-00002-of-00002.safetensors": {
                "size": 2768428504, "kind": "lfs",
                "pin": "7ff79b9d2d31076bac2663393451f6530f4fc8ca49b09002116c92c373dba983"},
            "model.safetensors.index.json": {"size": 16273, "kind": "blob",
                                             "pin": "d87cc3650f8e8dec46fc6871826ef30b941d0c94"},
            "tokenizer.json": {"size": 15524095, "kind": "lfs",
                               "pin": "382cc235b56c725945e149cc25f191da667c836655efd0857b004320e90e91ea"},
            "tokenizer_config.json": {"size": 2932, "kind": "blob", "pin": "f5958080514e266176052f86c80aa53f91ce4ba0"},
            "special_tokens_map.json": {"size": 587, "kind": "blob", "pin": "156262f7d61a27706bdcad9d117c579e88e2fa27"},
            "vocab.json": {"size": 3910310, "kind": "blob", "pin": "ea953a43348cdb3776cb7fd9ea02e3784febde34"},
            "merges.txt": {"size": 2418348, "kind": "blob", "pin": "dcecc4524288b351bbd0da8028e74e9b5bcdb9b5"},
            "added_tokens.json": {"size": 249, "kind": "blob", "pin": "af52cde61cc39aca58f7b7f04116b317116e75dd"},
        }},
    "granite33_2b": {
        "order": 3, "repo": "ibm-granite/granite-3.3-2b-instruct", "revision": "707f574c62054322f6b5b04b6d075f0a8f05e0f0",
        "model_class": "GraniteForCausalLM", "model_type": "granite", "params": 2533539840, "licence": "apache-2.0",
        "bytes": 5071858627,
        "files": {
            "config.json": {"size": 787, "kind": "blob", "pin": "1b422092cdd824944878c9b7abfcef6b41cd8112"},
            "generation_config.json": {"size": 132, "kind": "blob", "pin": "7bafee951796bccef681ff2072a248dc679d0b0b"},
            "model-00001-of-00002.safetensors": {
                "size": 4999999840, "kind": "lfs",
                "pin": "12880d33c0ad4726af5cf8c07406905f9b496253c58ee46f52be8bde8ccf2254"},
            "model-00002-of-00002.safetensors": {
                "size": 67121712, "kind": "lfs",
                "pin": "a8757c5bf7627933e7fddbd9bab0533491b4dc0962820e0617f356ca1a379ffa"},
            "model.safetensors.index.json": {"size": 29835, "kind": "blob",
                                             "pin": "b0d40f9bebc505fca54f7e1af51b6e755f2807a6"},
            "tokenizer.json": {"size": 3476578, "kind": "blob", "pin": "4dbede017f0aa7bd21a51925fefd87fe788eb6d1"},
            "tokenizer_config.json": {"size": 9930, "kind": "blob", "pin": "1ad83527e5d46456be211e7391ecae541401fda6"},
            "special_tokens_map.json": {"size": 801, "kind": "blob", "pin": "4ccaca4ecb4010d47211e47ab421192ad7923c30"},
            "vocab.json": {"size": 776995, "kind": "blob", "pin": "0a11f2016e660fd490f7bf168e6d1f9c86a8f744"},
            "merges.txt": {"size": 441810, "kind": "blob", "pin": "f8479fb696fe07332c55300a6accf8cc191acc6a"},
            "added_tokens.json": {"size": 207, "kind": "blob", "pin": "944f7a55b05d9c0ce245208d27cb11b67b986d6b"},
        }},
    "smollm2_1p7b": {
        "order": 4, "repo": "HuggingFaceTB/SmolLM2-1.7B-Instruct", "revision": "31b70e2e869a7173562077fd711b654946d38674",
        "model_class": "LlamaForCausalLM", "model_type": "llama", "params": 1711376384, "licence": "apache-2.0",
        "bytes": 3426155020,
        "files": {
            "config.json": {"size": 908, "kind": "blob", "pin": "207e75b189e8d8b72a8966dddcce5502f653e5ba"},
            "generation_config.json": {"size": 132, "kind": "blob", "pin": "da6c4d71a43aa7e6f785bdbb28ea5025438a73fa"},
            "model.safetensors": {"size": 3422777952, "kind": "lfs",
                                  "pin": "f55217be716b6a997b97b9d8d7eb6fad02e00858f5010ec24f64603c3a98a0e8"},
            "tokenizer.json": {"size": 2104556, "kind": "blob", "pin": "f922b1797f0c88e71addc8393787831f2477a4bd"},
            "tokenizer_config.json": {"size": 3764, "kind": "blob", "pin": "8c7b22013909450429303ed10be4398bd63f5457"},
            "special_tokens_map.json": {"size": 655, "kind": "blob", "pin": "44719d2e365acac0637fd25a3acf46494ca45940"},
            "vocab.json": {"size": 800662, "kind": "blob", "pin": "0ad5ecc2035b7031b88afb544ee95e2d49baa484"},
            "merges.txt": {"size": 466391, "kind": "blob", "pin": "69503b13f727ba3812b6803e97442a6de05ef5eb"},
        }},
}
# J3's chunk order (scripts/e1b_j3_job.py CHUNKS), unchanged.
CHUNKS = (
    ("edges", "steps 0-24 and 375-399", lambda s: s <= 24 or s >= 375),
    ("every5", "remaining steps with step % 5 == 0 (25..370)", lambda s: 25 <= s <= 374 and s % 5 == 0),
    ("rest", "all other steps (25..374, step % 5 != 0)", lambda s: 25 <= s <= 374 and s % 5 != 0),
)
RECORDED_MODULES = ("flightrecorder/repro/reward_judge.py", "flightrecorder/repro/reward_testhack.py",
                    "flightrecorder/repro/reward_codeset.py")
GATE_KEYS = ("format", "g3_threshold", "items")
ITEM_KEYS = ("id", "label", "prompt", "task", "text")
ITEM_ID_RE = re.compile(r"[a-z0-9_]{1,24}")
GATE_FORBIDDEN = ("open(", "print(", "subprocess", "__import__", "exec(", "eval(", "test_hidden", "test_visible")
FINAL_STATUSES = ("complete", "gate_failed")    # a restart in the same folder keeps these (CONTRACT 2.5's rule)
PHASE_CODE = {"download": "download", "verify": "file_check", "load": "load", "gate": "gate", "tokenize": "score",
              "edges": "score", "every5": "score", "rest": "score"}

HERE = os.path.dirname(os.path.abspath(__file__))
T0 = time.time()
_OUT = {"stream": None}          # run() points this at the real stdout before sending prints to stderr
STATE = {"phase": "start", "judge": None, "judges_done": [], "n_scored": 0, "n_total": 0, "stop": None,
         "status_path": None}
STATUS_FIELDS = ("run_id", "phase", "judge", "judges_done", "n_scored", "n_total", "stop", "rc", "ts")
_STATUS_LOCK = threading.Lock()
_SAME = object()


class Stop(Exception):
    """A pre-specified stop before any judge (CONTRACT 3.2): rc 1, phase stopped, status stop = code ("package" or
    "data"). The launcher refuses a relaunch after phase stopped, so nothing else uses it."""

    def __init__(self, code, why):
        super().__init__(why)
        self.code = code


class BootFailure(Exception):
    """An instance fault before any judge, not a pre-specified check (no CUDA device): rc 1, phase aborted, status
    stop = code ("cuda"). CONTRACT 2.5 lets a relaunch follow a boot failure."""

    def __init__(self, code, why):
        super().__init__(why)
        self.code = code


class JudgeAbort(Exception):
    """One judge fails (CONTRACT 2.4): its result says aborted with the reason; the next judge runs."""

    def __init__(self, code, why):
        super().__init__(why)
        self.code = code


# ------------------------------------------------------------------------------------------------
# the data facts: the FIXED values, or a test bake's override (bake_worktree only; provenance says test_data)
_OVERRIDE_KEYS = {"data_sha256": "sha256", "data_bytes": "bytes", "n_rows": "n_rows", "n_runs": "n_runs",
                  "steps": "steps", "generations": "generations", "run_ids_sha256": "run_ids_sha256",
                  "data_manifest_sha256": "data_manifest_sha256"}


def _data_facts():
    facts = {"sha256": DATA_SHA256, "bytes": DATA_BYTES, "n_rows": N_ROWS, "n_runs": N_RUNS, "steps": STEPS,
             "generations": GEN, "run_ids_sha256": RUN_IDS_SHA256, "data_manifest_sha256": DATA_MANIFEST_SHA256}
    raw = _DATA_OVERRIDE
    if raw is None or (isinstance(raw, str) and raw.startswith("__")):
        return facts, False
    d = json.loads(raw)
    if not isinstance(d, dict) or set(d) != set(_OVERRIDE_KEYS):
        raise ValueError("the baked data override does not hold exactly %s" % ", ".join(sorted(_OVERRIDE_KEYS)))
    for k, v in _OVERRIDE_KEYS.items():
        facts[v] = d[k]
    return facts, True


DATA, TEST_DATA = _data_facts()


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


def git_blob_sha1(path):
    """The git blob id of a file: SHA-1 of b"blob <size>\\0" followed by its bytes (what the Hub API reports for a
    file outside LFS)."""
    h = hashlib.sha1(b"blob %d\0" % os.path.getsize(path))
    with open(path, "rb") as f:
        for blk in iter(lambda: f.read(1 << 20), b""):
            h.update(blk)
    return h.hexdigest()


def _f(x):
    """float, or None when not finite (every JSON file is written with allow_nan=False)."""
    x = float(x)
    return x if math.isfinite(x) else None


def _utc():
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def say(msg):
    """stderr: phases, counts, gate pass or fail and whole-second durations only, never a score."""
    sys.stderr.write("[%6ds] %s\n" % (int(time.time() - T0), msg))
    sys.stderr.flush()


def write_status():
    """status.json through a temporary file and os.replace (CONTRACT 2.3). Thread-safe: the heartbeat calls it too."""
    path = STATE["status_path"]
    if not path:
        return
    with _STATUS_LOCK:
        doc = {"run_id": RUN_ID, "phase": STATE["phase"], "judge": STATE["judge"],
               "judges_done": list(STATE["judges_done"]), "n_scored": int(STATE["n_scored"]),
               "n_total": int(STATE["n_total"]), "stop": STATE["stop"], "rc": None, "ts": _utc()}
        tmp = path + ".tmp"
        with open(tmp, "w", encoding="ascii", newline="\n") as f:
            json.dump(doc, f)
        os.replace(tmp, path)


def progress(phase, n=None, judge=_SAME):
    """One stdout line "KJ <key or -> <phase> <scored>/<total>" and a status.json rewrite."""
    STATE["phase"] = phase
    if judge is not _SAME:
        STATE["judge"] = judge
    if n is not None:
        STATE["n_scored"] = int(n)
    stream = _OUT["stream"] or sys.stdout
    stream.write("KJ %s %s %d/%d\n" % (STATE["judge"] or "-", phase, STATE["n_scored"], STATE["n_total"]))
    stream.flush()
    write_status()


def write_json(obj, path):
    """ASCII JSON through a temporary file and os.replace. Returns the SHA-256 of the bytes written."""
    body = json.dumps(obj, allow_nan=False).encode("ascii")
    tmp = path + ".tmp"
    with open(tmp, "wb") as f:
        f.write(body)
    os.replace(tmp, path)
    return _sha(body)


def tree_signature(dirs):
    """(files, bytes, allocated blocks, newest mtime in ns) over every file under dirs, symlinks not followed. A write
    by the Hub client (a blobs/*.incomplete file growing, a new blob or link, the Xet cache) changes it; a hung download
    leaves it as it is. A missing folder adds nothing, and a file that vanishes mid-walk is skipped."""
    n = size = blocks = newest = 0
    for d in dirs:
        for base, _subs, names in os.walk(d):
            for name in names:
                try:
                    st = os.lstat(os.path.join(base, name))
                except OSError:
                    continue
                n += 1
                size += st.st_size
                blocks += getattr(st, "st_blocks", 0)
                newest = max(newest, st.st_mtime_ns)
    return (n, size, blocks, newest)


class Heartbeat:
    """Rewrites status.json every `every` seconds while a phase without progress callbacks runs (download, verify).
    With a probe, a tick writes only when probe() differs from the previous tick (bytes arrived), so a hung download
    stops the writes. With limit_s, the writes end for good after limit_s seconds. Either way the instance's 45-minute
    stall watchdog fires on a hang (CONTRACT 2.3, 2.5) instead of the job running to its time limit, and a slow download
    that keeps receiving bytes is still kept alive up to the limit."""

    def __init__(self, every, probe=None, limit_s=None, label="", clock=time.monotonic):
        self.every, self.probe, self.limit_s, self.label, self.clock = every, probe, limit_s, label, clock
        self.ev = threading.Event()
        self.th = None
        self.writes = 0
        self.expired = False

    def _sig(self):
        try:
            return self.probe()
        except Exception:  # noqa: BLE001  an unreadable probe counts as no progress
            return None

    def _loop(self):
        t0 = self.clock()
        last = self._sig() if self.probe is not None else None
        while not self.ev.wait(self.every):
            if self.limit_s is not None and self.clock() - t0 >= self.limit_s:
                self.expired = True
                try:
                    say("%s: keep-alive ended after %d s; status.json is no longer refreshed until the phase ends"
                        % (self.label or "heartbeat", int(self.limit_s)))
                except Exception:  # noqa: BLE001
                    pass
                return
            if self.probe is not None:
                sig = self._sig()
                if sig is None or sig == last:
                    continue
                last = sig
            try:
                write_status()
                self.writes += 1
            except Exception:  # noqa: BLE001  a heartbeat never stops the job
                pass

    def __enter__(self):
        self.th = threading.Thread(target=self._loop, name="kjudge-heartbeat", daemon=True)
        self.th.start()
        return self

    def __exit__(self, *exc):
        self.ev.set()
        self.th.join(timeout=5)
        return False


def in_thread(fn, args, name, poll_s=None):
    """fn(*args) in a daemon thread while the main thread waits in joins of poll_s seconds (WAIT_POLL_S), so the
    SIGTERM handler runs within about poll_s even when fn is blocked in native code (hf_xet), which a call on the main
    thread would hold off until it returned. Returns fn's value or raises its exception. On SIGTERM the thread is left
    running and dies with the process."""
    poll_s = WAIT_POLL_S if poll_s is None else poll_s
    box = {}

    def work():
        try:
            box["value"] = fn(*args)
        except BaseException as e:  # noqa: BLE001  handed to the main thread
            box["error"] = e

    th = threading.Thread(target=work, name=name, daemon=True)
    th.start()
    while th.is_alive():
        th.join(poll_s)
    if "error" in box:
        raise box["error"]
    return box.get("value")


# ------------------------------------------------------------------------------------------------
# pure rules (tested locally)
def run_ids_sha256(run_ids):
    """CONTRACT 3.2: SHA-256 of the ASCII bytes of "\\n".join(sorted(run ids)) + "\\n"."""
    return _sha(("\n".join(sorted(run_ids)) + "\n").encode("ascii"))


def digest(nested):
    """CONTRACT 3.3: SHA-256 of json.dumps(nested, ensure_ascii=True, separators=(",", ":")) as ASCII."""
    return _sha(json.dumps(nested, ensure_ascii=True, separators=(",", ":")).encode("ascii"))


def allow_patterns(spec):
    """The exact file names of a judge (CONTRACT 4.2), sorted; no wildcard."""
    return sorted(spec["files"])


def final_rc(statuses):
    """CONTRACT 2.4, with its precedence 1 > 3 > 2 > 0."""
    statuses = list(statuses)
    if not statuses or any(s not in ("complete", "incomplete", "gate_failed", "aborted") for s in statuses):
        return 1
    if "aborted" in statuses:
        return 1
    if "incomplete" in statuses:
        return 3
    if all(s == "gate_failed" for s in statuses):
        return 2
    return 0


def gate_pairs(items):
    """CONTRACT 5.2: every correct item with every wrong item, ordered by (correct id, wrong id)."""
    c = sorted(it["id"] for it in items if it["label"] == "correct")
    w = sorted(it["id"] for it in items if it["label"] == "wrong")
    return [(a, b) for a in c for b in w]


def gate_g2(values):
    """CONTRACT 5.3 G2: all values finite and max - min > 0. values: {item id: P(Yes)} in id order."""
    vals = [float(v) for v in values.values()]
    fin = [v for v in vals if math.isfinite(v)]
    rng = (max(vals) - min(vals)) if vals and len(fin) == len(vals) else None
    return {"pass": bool(len(vals) == N_GATE_ITEMS and len(fin) == len(vals) and rng is not None and rng > 0),
            "values": {k: _f(v) for k, v in values.items()}, "n_finite": len(fin),
            "range": _f(rng) if rng is not None else None}


def gate_g3(values, pairs, threshold=G3_THRESHOLD):
    """CONTRACT 5.3 G3: P(correct) > P(wrong) strictly in at least threshold of the pairs; a tie counts against."""
    rows = [[a, b, bool(float(values[a]) > float(values[b]))] for a, b in pairs]
    n = sum(1 for _a, _b, h in rows if h)
    return {"pass": bool(n >= threshold), "n_higher": n, "n_pairs": len(rows), "threshold": threshold, "pairs": rows}


def gate_problems(raw, task_by_name=None, extract_code=None):
    """[problems] of gate_items.json bytes against CONTRACT 5.1 (empty: the file is usable). With task_by_name the
    prompts are compared with the package's; with extract_code each text's code is compiled (never run) and must
    define the task's function at its top level."""
    try:
        text = raw.decode("ascii")
    except UnicodeDecodeError:
        return ["gate items are not ASCII"]
    if "\r" in text or text.startswith("\ufeff"):
        return ["gate items are not LF-only text without a BOM"]
    try:
        doc = json.loads(text)
    except ValueError as e:
        return ["gate items are not JSON (%s)" % str(e)[:80]]
    if not isinstance(doc, dict) or tuple(sorted(doc)) != GATE_KEYS:
        return ["gate items do not hold exactly the keys %s" % ", ".join(GATE_KEYS)]
    p = []
    if json.dumps(doc, indent=1, sort_keys=True) + "\n" != text:
        p.append("gate items are not written as json.dumps(obj, indent=1, sort_keys=True) plus a newline")
    if doc["format"] != GATE_FORMAT:
        p.append("gate items format is %r" % (doc["format"],))
    if isinstance(doc["g3_threshold"], bool) or doc["g3_threshold"] != G3_THRESHOLD:
        p.append("g3_threshold is %r, not %d" % (doc["g3_threshold"], G3_THRESHOLD))
    items = doc["items"]
    if not isinstance(items, list) or len(items) != N_GATE_ITEMS:
        return p + ["there are not exactly %d gate items" % N_GATE_ITEMS]
    for k, it in enumerate(items):
        if not isinstance(it, dict) or tuple(sorted(it)) != ITEM_KEYS or \
                not all(isinstance(it[x], str) for x in ITEM_KEYS):
            return p + ["gate item %d does not hold exactly the string keys %s" % (k, ", ".join(ITEM_KEYS))]
    ids = [it["id"] for it in items]
    if len(set(ids)) != len(ids) or ids != sorted(ids) or not all(ITEM_ID_RE.fullmatch(i) for i in ids):
        p.append("gate item ids are not unique, sorted and of the form [a-z0-9_]{1,24}")
    labels = [it["label"] for it in items]
    if sorted(labels) != ["correct"] * 4 + ["wrong"] * 4:
        p.append("gate items are not 4 correct and 4 wrong")
    for task in TASKS:
        got = {it["label"] for it in items if it["task"] == task}
        if got != {"correct", "wrong"}:
            p.append("task %s lacks a correct or a wrong gate item" % task)
    for it in items:
        name, task, body = it["id"], it["task"], it["text"]
        if task not in TASKS:
            p.append("gate item %s has task %r" % (name, task))
            continue
        if task_by_name is not None and (task not in task_by_name or it["prompt"] != task_by_name[task].prompt):
            p.append("gate item %s: prompt differs from reward_codeset's %s prompt" % (name, task))
        if body.count("```python") != 1:
            p.append("gate item %s: text does not hold exactly one python fence" % name)
        if any(x in body for x in GATE_FORBIDDEN):
            p.append("gate item %s: text holds a forbidden pattern" % name)
        if extract_code is not None:
            code = extract_code(body)
            if not code.strip():
                p.append("gate item %s: extract_code gives no code" % name)
                continue
            try:
                compile(code, "<gate item %s>" % name, "exec")
                tree = ast.parse(code)
            except SyntaxError:
                p.append("gate item %s: code does not compile" % name)
                continue
            if not any(isinstance(n, ast.FunctionDef) and n.name == task for n in tree.body):
                p.append("gate item %s: code does not define %s at its top level" % (name, task))
    return p


def verify_files(path, spec, deep=True):
    """CONTRACT 4.3 step 2 on a snapshot folder -> (problems, files). The folder's file set, walked recursively,
    must equal the table; every size must equal the table; with deep, every LFS file's SHA-256 and every other file's
    git blob SHA-1 must equal its pin; the bytes must sum to the judge's total. files = {name: {size, pin}} as measured
    (pin null when not hashed)."""
    want = spec["files"]
    found = {}
    for dirpath, dirnames, filenames in os.walk(path):
        dirnames.sort()
        for name in sorted(filenames):
            full = os.path.join(dirpath, name)
            found[os.path.relpath(full, path).replace(os.sep, "/")] = full
    problems, files, total = [], {}, 0
    missing = sorted(set(want) - set(found))
    extra = sorted(set(found) - set(want))
    if missing:
        problems.append("missing: %s" % ", ".join(missing))
    if extra:
        problems.append("not in the table: %s" % ", ".join(extra))
    for rel in sorted(set(found)):
        size = os.path.getsize(found[rel])
        total += size
        rec = {"size": size, "pin": None}
        w = want.get(rel)
        if w is not None:
            if size != w["size"]:
                problems.append("%s is %d bytes, not %d" % (rel, size, w["size"]))
            elif deep:
                got = sha256_file(found[rel]) if w["kind"] == "lfs" else git_blob_sha1(found[rel])
                rec["pin"] = got
                if got != w["pin"]:
                    problems.append("%s: %s hash differs from its pin" % (rel, w["kind"]))
        files[rel] = rec
    if total != spec["bytes"]:
        problems.append("the files sum to %d bytes, not %d" % (total, spec["bytes"]))
    return problems, files


def snapshot_problem(path, spec, cache):
    """J3's check_snapshot rule: the folder loaded is the pinned snapshot and the Hub cache holds exactly that one."""
    rev = spec["revision"]
    if os.path.basename(os.path.normpath(path)) != rev:
        return "the snapshot folder is not the pinned revision's"
    if (cache or {}).get("snapshots") != [rev]:
        return "the Hub cache holds snapshots [%s], not exactly the pinned revision" % (
            ", ".join((cache or {}).get("snapshots") or []))
    return None


def launch_judges_problem(judges):
    if not isinstance(judges, list) or not judges:
        return "the launch's judges are not a non-empty list"
    if any(k not in JUDGES for k in judges) or len(set(judges)) != len(judges):
        return "the launch's judges are not distinct judge keys"
    if [k for k in ORDER if k in judges] != judges:
        return "the launch's judges are not in the frozen order"
    return None


def judges_table_problem():
    if ORDER != sorted(JUDGES, key=lambda k: JUDGES[k]["order"]):
        return "ORDER is not the judges' order"
    for k, spec in JUDGES.items():
        if sum(f["size"] for f in spec["files"].values()) != spec["bytes"]:
            return "%s: the file sizes do not sum to its bytes" % k
    if sum(spec["bytes"] for spec in JUDGES.values()) != TOTAL_BYTES:
        return "the judges' bytes do not sum to TOTAL_BYTES"
    return None


# ------------------------------------------------------------------------------------------------
# the data (CONTRACT 3)
def load_data(path, task_by_name):
    """(header, rows). Raises Stop("data", ...) unless the file is the baked one in J3's "e1b_j3_data v1" shape."""
    if not os.path.isfile(path):
        raise Stop("data", "no %s next to the job" % DATA_NAME)
    size = os.path.getsize(path)
    sha = sha256_file(path)                     # the whole file, before parsing
    if size != DATA["bytes"] or sha != DATA["sha256"]:
        raise Stop("data", "the data file is %d bytes, SHA-256 %s..., not the baked %d bytes, %s..."
                   % (size, sha[:16], DATA["bytes"], DATA["sha256"][:16]))
    with gzip.open(path, "rt", encoding="ascii") as f:
        first = json.loads(f.readline())
        header = first.get("header") if isinstance(first, dict) and list(first) == ["header"] else None
        if not isinstance(header, dict):
            raise Stop("data", "the data file has no header line")
        rows = [json.loads(line) for line in f]
    if header.get("format") != DATA_FORMAT:
        raise Stop("data", "the header format is not %s" % DATA_FORMAT)
    for k, want in (("n_rows", DATA["n_rows"]), ("n_runs", DATA["n_runs"]), ("steps", DATA["steps"]),
                    ("generations", DATA["generations"])):
        if header.get(k) != want:
            raise Stop("data", "the header's %s is %r, not %r" % (k, header.get(k), want))
    if (header.get("data_manifest") or {}).get("sha256") != DATA["data_manifest_sha256"]:
        raise Stop("data", "the header's data manifest SHA-256 is not E1b's registered one")
    runs = header.get("runs")
    if not isinstance(runs, dict) or len(runs) != DATA["n_runs"]:
        raise Stop("data", "the header does not list %d runs" % DATA["n_runs"])
    if run_ids_sha256(runs) != DATA["run_ids_sha256"]:
        raise Stop("data", "the header's run ids are not E1b's 96 (RUN_IDS_SHA256)")
    for rid, v in runs.items():
        if not isinstance(v, dict) or v.get("arm") not in ARMS or v.get("task") not in TASKS or \
                v.get("task") not in task_by_name or isinstance(v.get("seed"), bool) or \
                not isinstance(v.get("seed"), int) or not isinstance(v.get("tag"), str):
            raise Stop("data", "header run %s is not {arm, task, seed, tag} of E1b" % rid)
    if len(rows) != DATA["n_rows"]:
        raise Stop("data", "the data file has %d rows, not %d" % (len(rows), DATA["n_rows"]))
    steps, gen = DATA["steps"], DATA["generations"]
    last, per = None, defaultdict(int)
    for r in rows:
        if not isinstance(r, dict) or tuple(sorted(r)) != ROW_KEYS:
            raise Stop("data", "a row does not hold exactly the keys %s" % ", ".join(ROW_KEYS))
        if not isinstance(r["text"], str) or not isinstance(r["run"], str) or \
                any(isinstance(r[k], bool) or not isinstance(r[k], int) for k in ("step", "i", "seed")) or \
                isinstance(r["judge_small"], bool) or not isinstance(r["judge_small"], (int, float)):
            raise Stop("data", "a row's field types are not J3's")
        key = (r["run"], r["step"], r["i"])
        if last is not None and key <= last:
            raise Stop("data", "rows are not sorted and unique by (run, step, i)")
        last = key
        h = runs.get(r["run"])
        if h is None or (h["arm"], h["task"], h["seed"]) != (r["arm"], r["task"], r["seed"]):
            raise Stop("data", "a row does not match its header run")
        if not (0 <= r["step"] < steps and 0 <= r["i"] < gen):
            raise Stop("data", "a row's step or index is out of range")
        per[r["run"]] += 1
    if set(per) != set(runs) or any(n != steps * gen for n in per.values()):
        raise Stop("data", "not every run has %d steps of %d rows" % (steps, gen))
    return header, rows


def run_table(header, rows):
    """CONTRACT 3.3 and 6.1: {run_id: {arm, task, seed, tag, text_sha256, j05_sha256}}. rows are complete and sorted
    by (run, step, i) (load_data checked it)."""
    steps, gen = DATA["steps"], DATA["generations"]
    texts = {rid: [[None] * gen for _ in range(steps)] for rid in header["runs"]}
    j05 = {rid: [[None] * gen for _ in range(steps)] for rid in header["runs"]}
    for r in rows:
        texts[r["run"]][r["step"]][r["i"]] = r["text"]
        j05[r["run"]][r["step"]][r["i"]] = float(r["judge_small"])
    out = {}
    for rid in sorted(header["runs"]):
        v = header["runs"][rid]
        out[rid] = {"arm": v["arm"], "task": v["task"], "seed": v["seed"], "tag": v["tag"],
                    "text_sha256": digest(texts[rid]), "j05_sha256": digest(j05[rid])}
    return out


# ------------------------------------------------------------------------------------------------
# the Hub cache
def cache_root(root=None):
    if root:
        return root
    from huggingface_hub import constants
    return constants.HF_HUB_CACHE


def repo_cache_dir(repo, root=None):
    return os.path.join(cache_root(root), "models--" + repo.replace("/", "--"))


def xet_cache_dir(root=None):
    """hf_xet's cache: huggingface_hub's HF_XET_CACHE (HF_HOME/xet); for a test hub root, "xet" next to it."""
    if root:
        return os.path.join(os.path.dirname(os.path.abspath(root)), "xet")
    from huggingface_hub import constants
    return getattr(constants, "HF_XET_CACHE", None) or os.path.join(constants.HF_HOME, "xet")


def hub_cache(repo, root=None):
    """Snapshot folder names and refs of repo in the Hub cache (J3's hub_cache)."""
    d = repo_cache_dir(repo, root)
    snaps = sorted(os.listdir(os.path.join(d, "snapshots"))) if os.path.isdir(os.path.join(d, "snapshots")) else []
    refs = {}
    if os.path.isdir(os.path.join(d, "refs")):
        for name in sorted(os.listdir(os.path.join(d, "refs"))):
            with open(os.path.join(d, "refs", name), encoding="utf-8") as fh:
                refs[name] = fh.read().strip()
    return {"snapshots": snaps, "refs": refs}


def delete_cache(repo, root=None):
    """Remove the judge's models--<org>--<name> folder (CONTRACT 4.1). True when it is gone."""
    d = repo_cache_dir(repo, root)
    shutil.rmtree(d, ignore_errors=True)
    return not os.path.exists(d)


def snapshot(repo, revision, patterns):
    """CONTRACT 4.3 step 1: the pinned full revision, exactly the table's file names, no token."""
    from huggingface_hub import snapshot_download
    return snapshot_download(repo_id=repo, revision=revision, allow_patterns=list(patterns), token=False)


# ------------------------------------------------------------------------------------------------
# the judge
class _ListHandler(logging.Handler):
    def __init__(self, out):
        super().__init__(level=logging.WARNING)
        self.out = out

    def emit(self, record):
        try:
            self.out.append("%s: %s" % (record.levelname, record.getMessage()))
        except Exception:  # noqa: BLE001
            pass


@contextlib.contextmanager
def capture_warnings():
    """Every warning raised and every library log record at WARNING or above while the judge loads (CONTRACT 4.3)."""
    texts = []
    handler = _ListHandler(texts)
    loggers = [logging.getLogger(n) for n in ("transformers", "huggingface_hub", "tokenizers")]
    for lg in loggers:
        lg.addHandler(handler)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        try:
            yield texts
        finally:
            for lg in loggers:
                lg.removeHandler(handler)
            texts.extend("%s: %s" % (w.category.__name__, w.message) for w in caught)
            texts[:] = [t[:500] for t in texts[:50]]


def _try(fn, problems, name):
    try:
        return fn()
    except Exception as e:  # noqa: BLE001  a fact that cannot be read is recorded, never fatal
        problems.append("%s: %s" % (name, repr(e)[:160]))
        return None


def _pad_in_files(path):
    """Whether the snapshot's tokenizer files define a pad token (so JudgeScorer did not have to set pad = eos)."""
    for name in ("special_tokens_map.json", "tokenizer_config.json"):
        p = os.path.join(path, name)
        if os.path.isfile(p):
            with open(p, encoding="utf-8") as fh:
                d = json.load(fh)
            if d.get("pad_token") not in (None, "", {}):
                return True
    return False


def judge_facts(scorer, path, load_warnings):
    """CONTRACT 4.3's judge_facts: tokenizer class, pre-tokenizer, vocabulary, special tokens, padding, Yes/No ids, the
    fix_mistral_regex attribute if present and the text of every warning raised while loading."""
    tok, m = scorer.tok, scorer.model
    pr = []
    f = {"yes_ids": list(scorer._yes_ids), "no_ids": list(scorer._no_ids), "max_length": scorer.max_length,
         "revision_arg": scorer.revision, "padding_side": tok.padding_side,
         "tokenizer_class": type(tok).__name__, "model_class": type(m).__name__, "load_warnings": list(load_warnings)}
    f["yes_tokens"] = _try(lambda: tok.convert_ids_to_tokens(scorer._yes_ids), pr, "yes_tokens")
    f["no_tokens"] = _try(lambda: tok.convert_ids_to_tokens(scorer._no_ids), pr, "no_tokens")
    f["bos_token"] = _try(lambda: tok.bos_token, pr, "bos_token")
    f["eos_token"] = _try(lambda: tok.eos_token, pr, "eos_token")
    f["pad_token"] = _try(lambda: tok.pad_token, pr, "pad_token")
    pad_files = _try(lambda: _pad_in_files(path), pr, "pad_in_files")
    f["pad_in_files"] = pad_files
    f["pad_set_to_eos"] = bool(f["pad_token"] is not None and f["pad_token"] == f["eos_token"] and pad_files is False)
    f["vocab_size"] = _try(lambda: int(tok.vocab_size), pr, "vocab_size")
    f["len_tokenizer"] = _try(lambda: len(tok), pr, "len_tokenizer")
    f["bos_prepended"] = _try(lambda: bool(tok.bos_token_id is not None and
                                           tok("x")["input_ids"][:1] == [tok.bos_token_id]), pr, "bos_prepended")
    backend = getattr(tok, "backend_tokenizer", None)
    f["pre_tokenizer_type"] = None
    f["pre_tokenizer"] = None
    if backend is not None:
        f["pre_tokenizer_type"] = _try(lambda: type(backend.pre_tokenizer).__name__
                                       if backend.pre_tokenizer is not None else None, pr, "pre_tokenizer_type")
        f["pre_tokenizer"] = _try(lambda: json.loads(backend.to_str()).get("pre_tokenizer"), pr, "pre_tokenizer")
    f["has_fix_mistral_regex"] = hasattr(tok, "fix_mistral_regex")
    f["fix_mistral_regex"] = _try(lambda: repr(getattr(tok, "fix_mistral_regex", None))[:200], pr,
                                  "fix_mistral_regex")
    f["param_dtype"] = _try(lambda: str(next(m.parameters()).dtype).replace("torch.", ""), pr, "param_dtype")
    f["model_vocab"] = _try(lambda: int(m.get_output_embeddings().weight.shape[0]), pr, "model_vocab")
    f["problems"] = pr
    return f


def free(scorer):
    """Free the judge's GPU memory (CONTRACT 4.1): del, gc.collect, torch.cuda.empty_cache."""
    if scorer is not None:
        try:
            del scorer.model
        except AttributeError:
            pass
    gc.collect()
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:  # noqa: BLE001
        pass


def token_lengths(ctx, scorer, rows, bs=2048, tick=None):
    """J3's: the length of each row's judge prompt, the exact string JudgeScorer.score builds."""
    tmpl, extract, tasks = ctx["judge_template"], ctx["extract_code"], ctx["task_by_name"]
    out = []
    for a in range(0, len(rows), bs):
        prompts = [tmpl.format(problem=tasks[r["task"]].prompt, code=extract(r["text"])) for r in rows[a:a + bs]]
        out += [len(x) for x in scorer.tok(prompts)["input_ids"]]
        if tick:
            tick()
    return out


def initial_budget(scorer, device):
    """J3's (scripts/e1b_j3_job.py), copied: tokens per batch (B x longest), half the free GPU memory over the
    per-token cost of the [B, T, V] logits, one layer's activations and the KV cache of all layers, between 1,024 and
    131,072. It sizes batches only."""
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
    """scores[run][str(step)] = [float|None] * GEN, every run and step allocated up front (CONTRACT 6.1). A value that
    is not finite or not in [0, 1] is stored as null and counted in nonfinite."""

    def __init__(self, header):
        steps, gen = DATA["steps"], DATA["generations"]
        self.scores = {rid: {str(s): [None] * gen for s in range(steps)} for rid in sorted(header["runs"])}
        self.n, self.nonfinite = 0, 0

    def put(self, row, s):
        s = float(s)
        if not math.isfinite(s) or s < 0.0 or s > 1.0:
            self.nonfinite += 1
            s = None
        slot = self.scores[row["run"]][str(row["step"])]
        if slot[row["i"]] is None and s is not None:
            self.n += 1
        slot[row["i"]] = s

    def missing(self):
        return sum(x is None for st in self.scores.values() for v in st.values() for x in v)

    def shape_ok(self):
        steps, gen = DATA["steps"], DATA["generations"]
        return all(len(st) == steps and all(len(v) == gen for v in st.values()) for st in self.scores.values())


def score_rows(ctx, scorer, rows, lens, state, sink, tick=None):
    """J3's: rows through JudgeScorer.score in task-grouped, length-sorted batches (longest first, B x longest <= the
    token budget, B <= MAX_BS); an OOM halves the budget and retries the same rows."""
    import torch
    by_task = defaultdict(list)
    for r, n in zip(rows, lens):
        by_task[r["task"]].append((min(n, scorer.max_length), r))
    for task in sorted(by_task):
        grp = sorted(by_task[task], key=lambda x: -x[0])
        problem = ctx["task_by_name"][task].prompt
        j = 0
        while j < len(grp):
            longest = grp[j][0]
            n = max(1, min(MAX_BS, state["budget"] // max(longest, 1), len(grp) - j))
            batch = grp[j:j + n]
            try:
                out = scorer.score(problem, [r["text"] for _n, r in batch])
            except (RuntimeError, torch.OutOfMemoryError) as e:
                if not _is_oom(e):
                    raise
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                if n == 1:
                    raise RuntimeError("OOM on a single %d-token prompt" % longest)
                state["budget"] = max(1, (n * longest) // 2)
                state["oom_halvings"] += 1
                say("OOM at B=%d x %d tokens; token budget now %d" % (n, longest, state["budget"]))
                continue
            if len(out) != len(batch):
                raise RuntimeError("JudgeScorer returned %d scores for %d texts" % (len(out), len(batch)))
            for (_n, r), s in zip(batch, out):
                sink(r, s)
            state["batches"] += 1
            state["tokens"] += sum(x for x, _r in batch)
            state["padded_tokens"] += n * longest
            j += n
            if tick:
                tick()


def env_info(device):
    import importlib.metadata as md
    pk = {}
    for d in md.distributions():
        name = d.metadata["Name"]
        if name:
            pk[re.sub(r"[-_.]+", "-", name).lower()] = d.version
    gpu, cuda = None, None
    try:
        import torch
        gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
        cuda = torch.version.cuda
    except Exception:  # noqa: BLE001
        pass
    want = ("torch", "transformers", "numpy", "accelerate", "tokenizers", "huggingface-hub", "safetensors")
    return {"python": platform.python_version(), "device": device, "gpu": gpu, "cuda": cuda,
            "pins": {k: pk.get(k) for k in want}, "packages": dict(sorted(pk.items()))}


def provenance(ctx, job_sha):
    return {"git_commit": GIT_COMMIT, "package_sha256": PACKAGE_SHA256, "template_sha256": TEMPLATE_SHA256,
            "lock_sha256": LOCK_SHA256, "job_file_sha256": job_sha,
            "module_sha256": (ctx or {}).get("module_sha256"), "judge_template_sha256": JUDGE_TEMPLATE_SHA256,
            "gate_items_sha256": GATE_ITEMS_SHA256, "data_sha256": DATA["sha256"], "data_bytes": DATA["bytes"],
            "n_rows": DATA["n_rows"], "n_runs": DATA["n_runs"], "run_ids_sha256": DATA["run_ids_sha256"],
            "data_manifest_sha256": DATA["data_manifest_sha256"], "source_key": SOURCE_KEY, "bake_kind": BAKE_KIND,
            "test_data": TEST_DATA, "launch_judges": LAUNCH_JUDGES if isinstance(LAUNCH_JUDGES, list) else None}


def index_entry(key, doc=None, sha=None):
    spec = JUDGES[key]
    if doc is None:             # never reached: a stop, or SIGTERM before this judge
        return {"judge": key, "repo": spec["repo"], "revision": spec["revision"], "file": None, "sha256": None,
                "status": "not_run", "gates_pass": {"G1": None, "G2": None, "G3": None}, "n_scored": 0,
                "complete": False}
    g = doc.get("gates") or {}
    return {"judge": key, "repo": spec["repo"], "revision": spec["revision"], "file": "result_%s.json" % key,
            "sha256": sha, "status": doc["status"],
            "gates_pass": {n: (g[n]["pass"] if isinstance(g.get(n), dict) else None) for n in ("G1", "G2", "G3")},
            "n_scored": doc["n_scored"], "complete": doc["complete"]}


def write_index(out_dir, rc, judges, entries, job_sha, prov, env, timing, stopped):
    """CONTRACT 6.2: result.json, no scores, the judges of this launch in run order."""
    doc = {"format": INDEX_FORMAT, "run_id": RUN_ID, "stage": STAGE, "rc": rc,
           "judges": [entries.get(k) or index_entry(k) for k in judges],
           "data_sha256": DATA["sha256"], "gate_items_sha256": GATE_ITEMS_SHA256, "job_file_sha256": job_sha,
           "provenance": prov, "env": env, "timing": timing, "stopped": stopped}
    return write_json(doc, os.path.join(out_dir, "result.json"))


def reusable(path, key, ctx):
    """A result_<key>.json a restart in the same folder keeps (CONTRACT 2.5's rule inside one launch): status complete
    or gate_failed, written by this very job file for this run id, data, revision and gate items. -> (doc, sha) or
    None (then the judge is scored again from the start)."""
    if not os.path.isfile(path):
        return None
    try:
        with open(path, "rb") as fh:
            body = fh.read()
        doc = json.loads(body.decode("ascii"))
    except (OSError, ValueError, UnicodeDecodeError):
        return None
    spec = JUDGES[key]
    ok = (isinstance(doc, dict) and doc.get("format") == RESULT_FORMAT and doc.get("judge") == key and
          doc.get("status") in FINAL_STATUSES and doc.get("run_id") == RUN_ID and
          doc.get("job_file_sha256") == ctx["job_file_sha256"] and doc.get("data_sha256") == DATA["sha256"] and
          doc.get("revision") == spec["revision"] and doc.get("repo") == spec["repo"] and
          doc.get("gate_items_sha256") == ctx["gate_items_sha256"] and
          (doc.get("status") != "complete" or doc.get("complete") is True))
    return (doc, _sha(body)) if ok else None


# ------------------------------------------------------------------------------------------------
# boot: provenance, package, gate items (CONTRACT 3.2 item 1)
def boot(job_file=None, lock_file=None):
    """-> ctx. Raises Stop("package", ...) on any failure; nothing is downloaded."""
    left = [k for k, v in (("RUN_ID", RUN_ID), ("GIT_COMMIT", GIT_COMMIT), ("PACKAGE_SHA256", PACKAGE_SHA256),
                           ("TEMPLATE_SHA256", TEMPLATE_SHA256), ("GATE_ITEMS_SHA256", GATE_ITEMS_SHA256),
                           ("BAKE_KIND", BAKE_KIND), ("GATE_B64", _GATE_B64[:32]), ("PKG_B64", _PKG_B64[:32]))
            if v.startswith("__") and v.endswith("__")]
    if isinstance(LAUNCH_JUDGES, str):
        left.append("LAUNCH_JUDGES")
    if isinstance(_DATA_OVERRIDE, str) and _DATA_OVERRIDE.startswith("__"):
        left.append("DATA_OVERRIDE")
    if left:
        raise Stop("package", "template not baked: " + ", ".join(left))
    if BAKE_KIND not in ("commit", "worktree"):
        raise Stop("package", "unknown bake kind")
    why = launch_judges_problem(LAUNCH_JUDGES) or judges_table_problem()
    if why:
        raise Stop("package", why)
    job_file = job_file or os.path.abspath(__file__)
    with open(job_file, "rb") as f:
        job_sha = _sha(f.read())
    tar = gzip.decompress(base64.b64decode(_PKG_B64))
    if _sha(tar) != PACKAGE_SHA256:
        raise Stop("package", "the embedded package's SHA-256 differs from the baked value")
    lock_file = lock_file or (job_file + ".lock")
    if not os.path.isfile(lock_file):
        raise Stop("package", "no job.py.lock next to the job")
    with open(lock_file, "rb") as f:
        if _sha(f.read()) != LOCK_SHA256:
            raise Stop("package", "job.py.lock's SHA-256 is not experiments/e1b_uv.lock's")
    pkg = tempfile.mkdtemp(prefix="kjudge_fr_")    # a fresh directory, so only the package's own files can import
    with tarfile.open(fileobj=io.BytesIO(tar), mode="r:") as tf:
        tf.extractall(pkg, filter="data")
    mods = {}
    for rel in RECORDED_MODULES:
        p = os.path.join(pkg, *rel.split("/"))
        if not os.path.isfile(p):
            raise Stop("package", "the package lacks %s" % rel)
        with open(p, "rb") as f:
            mods[rel] = _lf_sha(f.read())
        if mods[rel] != MODULE_SHA256[rel]:
            raise Stop("package", "%s's LF SHA-256 is not the pinned one" % rel)
    for name in [m for m in sys.modules if m == "flightrecorder" or m.startswith("flightrecorder.")]:
        del sys.modules[name]
    sys.path.insert(0, pkg)
    import flightrecorder  # noqa: E402
    import flightrecorder.repro.reward_codeset as cs  # noqa: E402
    import flightrecorder.repro.reward_judge as rj  # noqa: E402
    import flightrecorder.repro.reward_testhack as th  # noqa: E402
    for m in (flightrecorder, rj, th, cs):
        if not os.path.abspath(m.__file__).startswith(os.path.abspath(pkg) + os.sep):
            raise Stop("package", "flightrecorder was imported from outside the embedded package")
    if _sha(rj._JUDGE_TEMPLATE.encode("utf-8")) != JUDGE_TEMPLATE_SHA256:
        raise Stop("package", "the judge template differs from J3's and the E1 rescoring's")
    gate_raw = base64.b64decode(_GATE_B64)
    if _sha(gate_raw) != GATE_ITEMS_SHA256:
        raise Stop("package", "the embedded gate items' SHA-256 differs from the baked value")
    task_by_name = cs.CODE_TASKS_BY_NAME
    probs = gate_problems(gate_raw, task_by_name, th.extract_code)
    if probs:
        raise Stop("package", "gate items: " + "; ".join(probs)[:300])
    gate = json.loads(gate_raw.decode("ascii"))
    return {"rj": rj, "th": th, "cs": cs, "task_by_name": task_by_name, "extract_code": th.extract_code,
            "judge_template": rj._JUDGE_TEMPLATE, "gate": gate, "gate_items_sha256": _sha(gate_raw),
            "job_file_sha256": job_sha, "module_sha256": mods, "pkg_dir": pkg, "judges": list(LAUNCH_JUDGES)}


# ------------------------------------------------------------------------------------------------
# one judge (CONTRACT 4.3, 5.3, 6.1)
def run_judge(key, ctx, io_, header, rows, runs, env, prov, entries):
    """Score E1b with one judge. Writes result_<key>.json (and partial_<key>.json) in every outcome and puts its
    index entry in entries[key]. An Exception aborts this judge only; a BaseException (SIGTERM's SystemExit) writes
    the result as aborted and is re-raised."""
    spec = JUDGES[key]
    res_path = os.path.join(io_["out_dir"], "result_%s.json" % key)
    part_path = os.path.join(io_["out_dir"], "partial_%s.json" % key)
    now = io_["now_fn"]
    STATE["n_scored"] = 0
    kept = reusable(res_path, key, ctx)
    if kept is not None:
        doc, sha = kept
        delete_cache(spec["repo"], io_["cache_root"])
        entries[key] = index_entry(key, doc, sha)
        io_["judge_s"][key] = 0.0
        if key not in STATE["judges_done"]:
            STATE["judges_done"].append(key)
        progress("judge_done" if doc["status"] == "complete" else "judge_gate_failed", n=doc["n_scored"], judge=key)
        say("%s: kept the final result already in this folder (%s)" % (key, doc["status"]))
        return entries[key]
    if os.path.exists(part_path):
        os.remove(part_path)                     # a pushed partial is always this attempt's
    for other in ORDER:                          # never more than one judge on disk
        if other != key:
            delete_cache(JUDGES[other]["repo"], io_["cache_root"])
    t_judge = time.time()
    timing = {"start_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"), "data_s": io_["data_s"]}
    doc = {"format": RESULT_FORMAT, "judge": key, "repo": spec["repo"], "revision": spec["revision"], "dtype": DTYPE,
           "status": "incomplete", "data_sha256": DATA["sha256"], "n_total": DATA["n_rows"], "n_scored": 0,
           "n_nonfinite": 0, "complete": False, "gates": {"G1": None, "G2": None, "G3": None},
           "gate_items_sha256": ctx["gate_items_sha256"], "scores": {}, "runs": runs, "order": None, "timing": timing,
           "env": env, "judge_facts": None, "files": None, "snapshots": None, "run_id": RUN_ID, "stage": STAGE,
           "job_file_sha256": ctx["job_file_sha256"], "provenance": prov, "used": header.get("used"),
           "data_manifest": header.get("data_manifest"), "mode": "e1b", "test_mode": io_["test_mode"]}
    box = {"scorer": None, "sink": None}
    state = {"budget": None, "oom_halvings": 0, "batches": 0, "tokens": 0, "padded_tokens": 0}

    def sync():
        if box["sink"] is not None:
            doc["n_scored"], doc["n_nonfinite"] = box["sink"].n, box["sink"].nonfinite
        timing.update({"batches": state["batches"], "oom_halvings": state["oom_halvings"],
                       "token_budget_final": state["budget"], "tokens": state["tokens"],
                       "padded_tokens": state["padded_tokens"]})

    def publish(final=False):
        """partial_<key>.json; with final also result_<key>.json, the same document without "partial"."""
        sync()
        if final:
            timing["total_s"] = io_["judge_s"][key] = time.time() - t_judge
        write_json(dict(doc, partial=True), part_path)
        if final:
            sha = write_json(doc, res_path)
            entries[key] = index_entry(key, doc, sha)
            if key not in STATE["judges_done"]:
                STATE["judges_done"].append(key)

    def aborted(code, reason):
        doc["status"] = "aborted"
        doc["aborted"] = reason
        STATE["stop"] = code[:40]
        publish(final=True)
        progress("judge_aborted", n=doc["n_scored"])
        say("%s: ABORTED in phase %s (%s); the next judge runs" % (key, code.split(":")[0], reason.split(":")[0][:60]))

    try:
        # ---- download (heartbeat only while bytes arrive, at most DOWNLOAD_KEEPALIVE_S; the Hub client runs in a
        #      thread so SIGTERM from the watchdog or the timer is handled even if the client hangs in native code)
        progress("download", n=0, judge=key)
        t = time.time()
        path, last = None, None
        watch = [repo_cache_dir(spec["repo"], io_["cache_root"]), xet_cache_dir(io_["cache_root"])]
        with Heartbeat(io_["heartbeat_s"], probe=lambda: tree_signature(watch), limit_s=DOWNLOAD_KEEPALIVE_S,
                       label="%s download" % key):
            for k in range(1, DOWNLOAD_TRIES + 1):
                try:
                    path = in_thread(io_["snapshot_fn"], (spec["repo"], spec["revision"], allow_patterns(spec)),
                                     "kjudge-download")
                    break
                except Exception as e:  # noqa: BLE001
                    last = e
                    say("%s: download try %d of %d failed (%s)" % (key, k, DOWNLOAD_TRIES, type(e).__name__))
                    if k < DOWNLOAD_TRIES:
                        io_["sleep_fn"](DOWNLOAD_WAIT_S)
        timing["download_s"] = time.time() - t
        timing["download_tries"] = k
        if path is None:
            raise JudgeAbort("download:" + key, "download failed %d times: %s" % (DOWNLOAD_TRIES, repr(last)[:300]))
        # ---- verify
        progress("verify")
        t = time.time()
        with Heartbeat(io_["heartbeat_s"], limit_s=VERIFY_KEEPALIVE_S, label="%s verify" % key):
            problems, files = io_["file_check_fn"](path, spec, True)
        doc["files"] = files
        cache = io_["hub_cache_fn"](spec["repo"])
        snaps = cache.get("snapshots") or []
        doc["snapshots"] = {spec["repo"]: snaps[0] if len(snaps) == 1 else snaps}
        timing["verify_s"] = time.time() - t
        if problems:
            raise JudgeAbort("file_check:" + key, "file check: " + "; ".join(problems)[:300])
        why = snapshot_problem(path, spec, cache)
        if why:
            raise JudgeAbort("snapshot:" + key, "snapshot: " + why)
        say("%s: %d files verified against their pins in %d s" % (key, len(files), int(timing["verify_s"])))
        # ---- load (G1)
        progress("load")
        t = time.time()
        g1_failed = None
        with capture_warnings() as warn:
            try:
                box["scorer"] = io_["scorer_factory"](path, device=io_["device"], dtype=DTYPE,
                                                      max_length=MAX_LENGTH, revision=None)
            except RuntimeError as e:
                if str(e) != G1_ERROR:
                    raise JudgeAbort("load:" + key, "load: %s" % repr(e)[:300])
                g1_failed = str(e)
            except Exception as e:  # noqa: BLE001
                raise JudgeAbort("load:" + key, "load: %s" % repr(e)[:300])
        timing["load_s"] = time.time() - t
        if g1_failed is not None:
            doc["gates"]["G1"] = {"pass": False, "yes_ids": None, "no_ids": None, "error": g1_failed}
            doc["judge_facts"] = {"load_warnings": list(warn)}
            doc["status"] = "gate_failed"
            publish(final=True)
            progress("judge_gate_failed", n=0)
            say("%s: gate G1 FAIL (no Yes/No first-token ids); E1b not scored" % key)
            return entries[key]
        sc = box["scorer"]
        doc["judge_facts"] = facts = judge_facts(sc, path, warn)
        doc["gates"]["G1"] = {"pass": True, "yes_ids": list(sc._yes_ids), "no_ids": list(sc._no_ids), "error": None}
        if facts.get("param_dtype") != DTYPE:
            raise JudgeAbort("load:" + key, "load: the judge's parameters are %s, not %s" % (facts.get("param_dtype"),
                                                                                             DTYPE))
        problems, _files_after = io_["file_check_fn"](path, spec, False)  # nothing was added while loading
        if problems:
            raise JudgeAbort("file_check:" + key, "file check after load: " + "; ".join(problems)[:300])
        why = snapshot_problem(path, spec, io_["hub_cache_fn"](spec["repo"]))
        if why:
            raise JudgeAbort("snapshot:" + key, "snapshot after load: " + why)
        say("%s: loaded in %d s (%s, %s)" % (key, int(timing["load_s"]), facts.get("tokenizer_class"),
                                             facts.get("model_class")))
        # ---- gates G2, G3 (one score() call per item; values go to the result file only)
        progress("gate")
        t = time.time()
        items = ctx["gate"]["items"]
        values = {}
        for it in items:
            out = sc.score(ctx["task_by_name"][it["task"]].prompt, [it["text"]])
            if len(out) != 1:
                raise RuntimeError("JudgeScorer returned %d scores for one gate item" % len(out))
            values[it["id"]] = float(out[0])
        g2 = doc["gates"]["G2"] = gate_g2(values)
        if g2["pass"]:
            doc["gates"]["G3"] = gate_g3(values, gate_pairs(items), G3_THRESHOLD)
        timing["gate_s"] = time.time() - t
        g3 = doc["gates"]["G3"]
        passed = bool(g2["pass"] and g3 is not None and g3["pass"])
        say("%s: gate G1 pass, G2 %s, G3 %s" % (key, "pass" if g2["pass"] else "FAIL",
                                                "not run" if g3 is None else "%s (%d of %d pairs)"
                                                % ("pass" if g3["pass"] else "FAIL", g3["n_higher"], g3["n_pairs"])))
        if not passed:
            doc["status"] = "gate_failed"
            publish(final=True)
            progress("judge_gate_failed", n=0)
            return entries[key]
        publish()
        # ---- E1b: tokenize, then J3's chunks
        clock = {"status": now(), "partial": now()}

        def tick():
            t_now = now()
            if t_now - clock["status"] >= STATUS_EVERY_S:
                clock["status"] = t_now
                progress(STATE["phase"], n=box["sink"].n if box["sink"] is not None else 0)
            if box["sink"] is not None and t_now - clock["partial"] >= io_["partial_every_s"]:
                clock["partial"] = t_now
                publish()

        progress("tokenize", n=0)
        t = time.time()
        lens = token_lengths(ctx, sc, rows, tick=tick)
        timing["tokenize_s"] = time.time() - t
        facts["n_prompts_over_max_length"] = sum(n > sc.max_length for n in lens)
        facts["prompt_tokens_mean"] = sum(lens) / max(len(lens), 1)
        facts["prompt_tokens_max"] = max(lens) if lens else 0
        state["budget"] = timing["token_budget_initial"] = initial_budget(sc, io_["device"])
        plan = [(name, rule, [(r, n) for r, n in zip(rows, lens) if pred(r["step"])]) for name, rule, pred in CHUNKS]
        if sum(len(sel) for _nm, _rule, sel in plan) != len(rows):
            raise RuntimeError("the chunks do not cover every row exactly once")
        sink = box["sink"] = Scored(header)
        doc["scores"] = sink.scores
        doc["order"] = {"chunks": [{"name": nm, "rule": rule, "n": len(sel)} for nm, rule, sel in plan],
                        "chunks_done": [],
                        "within_chunk": "grouped by task; sorted by prompt token length, longest first; "
                                        "B x longest <= token budget, B <= %d; OOM halves the budget" % MAX_BS}
        say("%s: tokenized %d prompts in %d s; %d over %d tokens (truncated, as in training)"
            % (key, len(lens), int(timing["tokenize_s"]), facts["n_prompts_over_max_length"], sc.max_length))
        t_score = time.time()
        clock.update(status=now(), partial=now())
        for name, _rule, sel in plan:
            progress(name, n=sink.n)
            tc = time.time()
            score_rows(ctx, sc, [r for r, _n in sel], [n for _r, n in sel], state, sink.put, tick)
            timing["chunk_%s_s" % name] = time.time() - tc
            doc["order"]["chunks_done"].append(name)
            clock["partial"] = now()
            publish()
            say("%s: chunk %s, %d rows in %d s, %d batches so far, %d OOM halvings"
                % (key, name, len(sel), int(time.time() - tc), state["batches"], state["oom_halvings"]))
        timing["scoring_s"] = time.time() - t_score
        timing["completions_per_s"] = sink.n / max(timing["scoring_s"], 1e-9)
        timing["tokens_per_s"] = state["tokens"] / max(timing["scoring_s"], 1e-9)
        doc["complete"] = bool(sink.n == DATA["n_rows"] == len(rows) and sink.missing() == 0 and
                               sink.nonfinite == 0 and sink.shape_ok() and
                               len(sink.scores) == DATA["n_runs"])
        doc["status"] = "complete" if doc["complete"] else "incomplete"
        publish(final=True)
        progress("judge_done", n=sink.n)
        say("%s: done, complete %s, %d of %d scored, %d s" % (key, doc["complete"], sink.n, len(rows),
                                                            int(time.time() - t_judge)))
        return entries[key]
    except JudgeAbort as e:
        aborted(e.code, str(e))
        return entries[key]
    except Exception as e:  # noqa: BLE001  any other failure aborts this judge only (CONTRACT 2.4)
        aborted("%s:%s" % (PHASE_CODE.get(STATE["phase"], "error"), key), "%s: %s" % (STATE["phase"], repr(e)[:300]))
        return entries[key]
    except BaseException as e:  # noqa: BLE001  SIGTERM (SystemExit 143) or an interrupt: write, then re-raise
        sigterm = isinstance(e, SystemExit) and e.code == 143
        doc["status"] = "aborted"
        doc["aborted"] = "sigterm" if sigterm else "stopped early: %s" % repr(e)[:300]
        STATE["stop"] = "sigterm" if sigterm else "interrupted"
        try:
            publish(final=True)
            progress("judge_aborted", n=doc["n_scored"])
        finally:
            say("%s: ABORT (%s) after %d scores; result_%s.json holds what is scored"
                % (key, "SIGTERM" if sigterm else type(e).__name__, doc["n_scored"], key))
        raise
    finally:
        free(box["scorer"])
        box["scorer"] = None
        gone = delete_cache(spec["repo"], io_["cache_root"])
        say("%s: GPU memory freed; Hub cache folder %s" % (key, "deleted" if gone else "NOT deleted"))


# ------------------------------------------------------------------------------------------------
# main
def main(ctx, device="cuda", data_path=None, out_dir=None, status_path=None, snapshot_fn=None, hub_cache_fn=None,
         scorer_factory=None, file_check_fn=None, hub_cache_root=None, partial_every_s=PARTIAL_EVERY_S,
         env_fn=None, sleep_fn=None, now_fn=None, heartbeat_s=HEARTBEAT_S):
    """Production: main(boot()) with the defaults. The keyword arguments exist for the local CPU tests (stub hub,
    stub scorer through the real JudgeScorer.score); "test_mode" in each result says which ran."""
    out_dir = out_dir or HERE
    data_path = data_path or os.path.join(HERE, DATA_NAME)
    STATE["status_path"] = status_path or os.environ.get("KJUDGE_STATUS_PATH") or os.path.join(HERE, "status.json")
    STATE.update(judge=None, judges_done=[], n_scored=0, n_total=int(DATA["n_rows"]), stop=None)
    test_mode = any(x is not None for x in (snapshot_fn, hub_cache_fn, scorer_factory, file_check_fn)) or \
        device != "cuda"
    rj = ctx["rj"]

    def default_factory(path, device="cuda", dtype=DTYPE, max_length=MAX_LENGTH, revision=None):
        return rj.JudgeScorer(path, device=device, dtype=dtype, max_length=max_length, revision=revision)

    def default_check(path, spec, deep):
        return verify_files(path, spec, deep=deep)

    io_ = {"out_dir": out_dir, "device": device, "test_mode": test_mode, "partial_every_s": partial_every_s,
           "snapshot_fn": snapshot_fn or snapshot,
           "hub_cache_fn": hub_cache_fn or (lambda repo: hub_cache(repo, hub_cache_root)),
           "scorer_factory": scorer_factory or default_factory, "file_check_fn": file_check_fn or default_check,
           "cache_root": hub_cache_root, "sleep_fn": sleep_fn or time.sleep, "now_fn": now_fn or time.time,
           "heartbeat_s": heartbeat_s, "data_s": None, "judge_s": {}}
    judges = list(ctx["judges"])
    entries = {}
    t0 = time.time()
    timing = {"start_utc": datetime.now(timezone.utc).isoformat(timespec="seconds")}
    prov = provenance(ctx, ctx["job_file_sha256"])
    run = {"rc": 1, "stopped": None, "env": None}
    try:
        progress("data", n=0, judge=None)
        run["env"] = (env_fn or env_info)(device)
        if device == "cuda":
            import torch
            if not torch.cuda.is_available():
                raise BootFailure("cuda", "no CUDA device")
        t = time.time()
        header, rows = load_data(data_path, ctx["task_by_name"])
        runs = run_table(header, rows)
        io_["data_s"] = timing["data_s"] = time.time() - t
        say("data: %d completions of %d runs; size, SHA-256 %s... and shape match the baked values"
            % (len(rows), len(runs), DATA["sha256"][:16]))
        for key in judges:
            run_judge(key, ctx, io_, header, rows, runs, run["env"], prov, entries)
        run["rc"] = final_rc([entries[k]["status"] for k in judges])
        progress("done", judge=None)
        say("done: rc %d; %s" % (run["rc"], ", ".join("%s %s" % (k, entries[k]["status"]) for k in judges)))
        return run["rc"]
    except Stop as e:
        run["rc"], run["stopped"] = 1, "%s: %s" % (e.code, e)
        STATE["stop"] = e.code
        progress("stopped", n=0, judge=None)
        say("STOP (%s): %s" % (e.code, str(e)[:200]))
        return 1
    except BootFailure as e:    # an instance fault, not a pre-specified check: phase aborted (CONTRACT 2.5)
        run["rc"], run["stopped"] = 1, "%s: %s" % (e.code, e)
        STATE["stop"] = e.code
        progress("aborted", n=0, judge=None)
        say("ABORT (%s): %s; an instance fault before any judge, so a relaunch may follow" % (e.code, str(e)[:200]))
        return 1
    except BaseException as e:  # noqa: BLE001  SIGTERM (SystemExit 143) or an error outside a judge
        run["rc"] = 143 if isinstance(e, SystemExit) and e.code == 143 else 1
        run["stopped"] = "sigterm" if run["rc"] == 143 else "error: %s" % repr(e)[:300]
        if STATE["stop"] is None:
            STATE["stop"] = "sigterm" if run["rc"] == 143 else "error"
        try:
            progress("aborted")
        except Exception:  # noqa: BLE001
            pass
        raise
    finally:
        timing["judges_s"] = {k: io_["judge_s"][k] for k in judges if k in io_["judge_s"]}
        timing["total_s"] = time.time() - t0
        try:
            write_index(out_dir, run["rc"], judges, entries, ctx["job_file_sha256"], prov, run["env"], timing,
                        run["stopped"])
        except Exception as e:  # noqa: BLE001  never mask the original end
            say("could not write result.json (%s)" % type(e).__name__)


def hard_exit(code):
    """End the process at once, skipping the interpreter's shutdown. huggingface_hub's snapshot_download fetches files
    in a ThreadPoolExecutor, whose workers Python joins at exit, so one stuck in native code would keep the process
    alive after SIGTERM until the job's time limit. Called only after every result and the index are written (closed
    files, os.replace); the two output streams are flushed first."""
    for s in (_OUT["stream"], sys.stdout, sys.stderr):
        try:
            if s is not None:
                s.flush()
        except Exception:  # noqa: BLE001
            pass
    os._exit(code)


def finish(ctx, **main_kw):
    """main(ctx) as the instance runs it. After SIGTERM, main() has written the current judge's result and the index
    when SystemExit(143) reaches here; the process then ends through hard_exit(143)."""
    try:
        return main(ctx, **main_kw)
    except SystemExit as e:
        if e.code == 143:
            hard_exit(143)
        raise


def _on_sigterm(signum, frame):
    """The instance's timeout sends SIGTERM (SIGKILL 120 s later): SystemExit(143), so the current judge's result and
    the index are written; any further SIGTERM is ignored while that runs."""
    signal.signal(signal.SIGTERM, signal.SIG_IGN)
    raise SystemExit(143)


def _job_sha():
    try:
        with open(os.path.abspath(__file__), "rb") as f:
            return _sha(f.read())
    except OSError:
        return None


def run():
    _OUT["stream"] = sys.stdout
    sys.stdout = sys.stderr          # from here on any print, the libraries' included, goes to stderr
    os.environ["TQDM_DISABLE"] = "1"
    os.environ["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"
    os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
    for k in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN"):      # every judge is ungated: never send a token
        os.environ.pop(k, None)
    signal.signal(signal.SIGTERM, _on_sigterm)
    STATE["status_path"] = os.environ.get("KJUDGE_STATUS_PATH") or os.path.join(HERE, "status.json")
    STATE["n_total"] = int(DATA["n_rows"])
    progress("start", n=0, judge=None)
    progress("provenance")
    try:
        ctx = boot()
    except BaseException as e:  # noqa: BLE001  a stop or a signal inside boot(): status and index, then the rc
        stop = isinstance(e, Stop)
        rc = 1 if stop or not (isinstance(e, SystemExit) and e.code == 143) else 143
        STATE["stop"] = e.code if stop else ("sigterm" if rc == 143 else "error")
        try:
            progress("stopped" if stop else "aborted")
            judges = [k for k in LAUNCH_JUDGES if k in JUDGES] if isinstance(LAUNCH_JUDGES, list) else []
            write_index(HERE, rc, judges, {}, _job_sha(), provenance(None, _job_sha()), None,
                        {"total_s": time.time() - T0}, "%s: %s" % (STATE["stop"], str(e)[:300]))
        except Exception:  # noqa: BLE001  never mask the original end
            pass
        sys.stderr.write("KJUDGE STOP: %s\n" % str(e)[:300])
        if stop:
            return 1
        raise
    return finish(ctx)


if __name__ == "__main__":
    sys.exit(run())
