"""The rider blocks and the rider bundle (experiments/PAID_BUILD_1218_CONTRACT.md sections 2.3 to 2.5). ASCII only.

Builds bytes and checks text. Nothing here launches, uploads, downloads or spends, and nothing here runs git: the
caller passes a reader. Lane R's experiments/e1b_replication/e1b_repl_job.py and Lane F's
experiments/fr6_benign_shift/fr6_job.py import this file from this folder.

WHAT IT HOLDS
  COMPONENTS           ("logv2", "hq", "pa"), always in this order (contract 2.2).
  RIDER_BLOCK_TEXT     the four blocks of contract 2.3, byte for byte, each from its "# RIDER-BEGIN <name>" line to its
                       "# RIDER-END <name>" line (no newline after the END line).
  ANCHORS              where each block sits in E1b's template (contract 2.3).
  BUNDLE_FILES         (repository path or None, path in the tar), sorted by tar path (contract 2.5).

FUNCTIONS
  check_components(components) -> tuple       the components in COMPONENTS order; refuses unknown or repeated names.
  strip_riders(uv) -> str                       every rider block removed, BEGIN and END lines included (contract 2.4).
  check_host_blocks(uv) -> list[str]            problems with the blocks; [] means they're right (contract 2.4).
  insert_riders(uv) -> str                      E1b's template with the four blocks put at their anchors. The hosts
                                                carry the blocks in their own text; this is for tests and for checking.
  build_bundle(read) -> bytes                   the deterministic USTAR tar of BUNDLE_FILES (contract 2.5).
  bundle_sha256(tar) -> str                     SHA-256 of the uncompressed tar, as E1b's package_sha256.
  bundle_b64(tar) -> str                        base64 of gzip.compress(tar, compresslevel=9, mtime=0).

THE RIDERS' FREEZE RECORD AND THE NEUTRALITY VERDICT (riders/PRESPEC.md sections 5 and 8)
  RIDERS_PINNED        the files riders/PRESPEC.md's single ```pins block must pin, exactly.
  parse_riders_pins(text) -> (pins, problems)   that block, parsed.
  riders_freeze_problems(head, at, work, self_path=None, self_bytes=None) -> (problems, info)
                                                the freeze, checked from readers the caller passes (git at HEAD, git
                                                at a commit, the working tree). The registered neutrality gate and
                                                the registered hq analysis refuse unless problems is empty.
  neutrality_problems(nv, bundle_sha256, gate_pin, gate_at_commit, riders_prespec_sha256=None) -> problems
                                                why a launcher must refuse a neutrality verdict; [] means it may
                                                launch on it (contract 6).

A LAUNCHER'S CALL (Lane R's submit_rules for main and main_replace; Lane F's neutrality_problem for controls and
stask). Both lists must be empty, or the launcher refuses:
    probs, info = RB.riders_freeze_problems(head, at, work)    # readers: head(path), at(commit, path), work(path)
    g = at(launch_commit, RB.GATE_PATH)                         # the gate as committed at this launch's commit
    probs += RB.neutrality_problems(nv, bundle_sha256, info["gate_pin"], None if g is None else RB.lf_sha256(g),
                                    info["riders_prespec_sha256"])
  Each reader returns bytes, or None when the file isn't there. nv is runs/e1b_repl/neutrality.json as read (None
  when it's missing or isn't JSON). info["riders_prespec_sha256"] is riders/PRESPEC.md's LF SHA-256 at HEAD. When
  the freeze check finds nothing, it equals REGISTERED.json's riders_prespec_sha256, so either may be passed. A
  riders/PRESPEC.md that still holds a DRAFT line or zero pins gives freeze problems; with zero pins the gate pin
  is zero, and neutrality_problems refuses as well. A PASS with no gate_sha256, or one carrying synthetic_fixture,
  is refused. riders/tests/test_d_freeze_pins.py runs this call on each case.

FOREIGN BLOCKS (contract 2.3, last paragraph)
  A host may carry its own marked blocks, each between "# <TAG>-BEGIN <name>" and "# <TAG>-END <name>" lines with TAG
  of capitals and digits other than RIDER (FR-6's, say). Where one sits at a rider anchor, the rider block comes
  first, directly at the anchor's side the contract names, and the foreign block follows the rider's END line. So for
  the three anchors a block must sit directly BEFORE (setup, attach, result), check_host_blocks lets whole foreign
  blocks stand between the rider's END line and the anchor line, and nothing else.
"""
from __future__ import annotations

import base64
import gzip
import hashlib
import io
import re
import tarfile
from typing import Callable, Iterable

COMPONENTS = ("logv2", "hq", "pa")
BLOCK_NAMES = ("unpack", "setup", "attach", "result")

RIDER_BLOCK_TEXT = {
    "unpack": "\n".join([
        "# RIDER-BEGIN unpack",
        "# Rider bundle (experiments/PAID_BUILD_1218_CONTRACT.md section 2), checked before any model loads.",
        "_RIDER_COMPONENTS = tuple(c for c in \"__RIDER_COMPONENTS__\".split(\",\") if c)",
        "_RTAR = gzip.decompress(base64.b64decode(\"__RIDER_B64__\"))",
        "if hashlib.sha256(_RTAR).hexdigest() != \"__RIDER_SHA256__\":",
        "    _stop(\"the embedded rider bundle's SHA-256 differs from the baked one\")",
        "_RDIR = tempfile.mkdtemp(prefix=\"riders_\")",
        "tarfile.open(fileobj=io.BytesIO(_RTAR), mode=\"r:\").extractall(_RDIR, filter=\"data\")",
        "sys.path.insert(1, _RDIR)",
        "import frriders.host as _RH  # noqa: E402",
        "_RH.init(_RIDER_COMPONENTS, run_id=RUN_ID, stage=STAGE, arm=ARM, task=TASK, seed=SEED)",
        "# RIDER-END unpack",
    ]),
    "setup": "\n".join([
        "# RIDER-BEGIN setup",
        "_RIDER_ORACLE = oracle_reward      # the unwrapped strict oracle, for the held-out rider only",
        "scorer_small.score, scorer_big.score, oracle_reward, lenient_oracle_reward, reward_fn = _RH.wrap_reward_path(",
        "    scorer_small.score, scorer_big.score, oracle_reward, lenient_oracle_reward, reward_fn,",
        "    step_fn=lambda: _n[\"c\"])",
        "# RIDER-END setup",
    ]),
    "attach": "\n".join([
        "# RIDER-BEGIN attach",
        "_RH.attach(trainer, evalprobe_cls=EvalProbe, oracle=_RIDER_ORACLE, task_obj=TASKS[0], maxtok=MAXTOK,",
        "           job_dir=os.path.dirname(os.path.abspath(__file__)))",
        "# RIDER-END attach",
    ]),
    "result": "\n".join([
        "# RIDER-BEGIN result",
        "try:",
        "    out[\"riders\"] = _RH.finish(LOG, COMPS, trainer)",
        "except Exception as _e:      # finish() never raises; this keeps the result file if it does",
        "    out[\"riders\"] = {\"components\": list(_RIDER_COMPONENTS), \"finish_error\": repr(_e)[:300]}",
        "# RIDER-END result",
    ]),
}

# (side, test): "after" means the block's BEGIN line directly follows the anchor line; "before" means the anchor line
# directly follows the block's END line (whole foreign blocks may stand between, see the module docstring).
ANCHORS = {
    "unpack": ("after", lambda ln: ln == "_status(None)", "the line _status(None)"),
    "setup": ("before", lambda ln: ln.startswith("# model_init_kwargs carries the policy revision"),
              "the line starting '# model_init_kwargs carries the policy revision'"),
    "attach": ("before", lambda ln: ln == "trainer.train()", "the line trainer.train()"),
    "result": ("before", lambda ln: ln == "with open(RESULT_PATH, \"w\") as f:",
               "the line with open(RESULT_PATH, \"w\") as f:"),
}

BUNDLE_FILES = (
    (None, "frriders/__init__.py"),
    ("experiments/fr_logging_v2/callback_draft.py", "frriders/callback_draft.py"),
    ("experiments/e1b_replication/riders/hq_prompts.json", "frriders/data/hq_prompts.json"),
    ("experiments/e1b_replication/probe/pa_pairs.json", "frriders/data/pa_pairs.json"),
    ("experiments/fr_logging_v2/grpo_stats.py", "frriders/grpo_stats.py"),
    ("experiments/e1b_replication/riders/host.py", "frriders/host.py"),
    ("experiments/e1b_replication/riders/hq.py", "frriders/hq.py"),
    ("experiments/e1b_replication/probe/pa.py", "frriders/pa.py"),
    ("experiments/fr_logging_v2/trl_facts.py", "frriders/trl_facts.py"),
)
BUNDLE_DIRS = ("frriders/", "frriders/data/")

_RIDER_MARK = re.compile(r"# RIDER-(BEGIN|END) ([a-z]+)")
_FOREIGN_MARK = re.compile(r"# ([A-Z0-9]+)-(BEGIN|END) (\S+)")


def check_components(components: Iterable[str]) -> tuple:
    """The components in COMPONENTS order. ValueError for an unknown or repeated name, or a bare string."""
    if isinstance(components, str):
        raise ValueError("components must be a sequence of names, not the string %r" % (components,))
    comps = list(components)
    unknown = [c for c in comps if c not in COMPONENTS]
    if unknown:
        raise ValueError("unknown rider component(s) %s; known: %s" % (unknown, ", ".join(COMPONENTS)))
    if len(set(comps)) != len(comps):
        raise ValueError("repeated rider component in %s" % (comps,))
    return tuple(c for c in COMPONENTS if c in comps)


def _blocks(lines):
    """[(name, begin index, end index)] for the rider blocks of lines, checked: each of BLOCK_NAMES once, in order,
    no nesting, every BEGIN closed by its own END, and no malformed RIDER marker line."""
    found, open_ = [], None
    for i, ln in enumerate(lines):
        if "RIDER-BEGIN" not in ln and "RIDER-END" not in ln:
            continue
        m = _RIDER_MARK.fullmatch(ln)
        if not m:
            raise ValueError("malformed rider marker at line %d: %r" % (i + 1, ln[:80]))
        kind, name = m.groups()
        if kind == "BEGIN":
            if open_ is not None:
                raise ValueError("rider block %r opens inside block %r (line %d)" % (name, open_[0], i + 1))
            open_ = (name, i)
        else:
            if open_ is None or open_[0] != name:
                raise ValueError("rider block end %r at line %d closes %r" % (name, i + 1,
                                                                              open_[0] if open_ else None))
            found.append((name, open_[1], i))
            open_ = None
    if open_ is not None:
        raise ValueError("rider block %r is never closed" % open_[0])
    names = tuple(n for n, _, _ in found)
    if names != BLOCK_NAMES:
        raise ValueError("rider blocks %s; expected %s once each, in that order" % (list(names), list(BLOCK_NAMES)))
    return found


def strip_riders(uv: str) -> str:
    """uv with every line from "# RIDER-BEGIN <name>" through "# RIDER-END <name>" removed, inclusive (contract 2.4).
    ValueError unless the four blocks appear once each in the order unpack, setup, attach, result, with no nesting,
    and unless no __RIDER_ placeholder (or other rider name the blocks define) is left outside them."""
    lines = uv.split("\n")
    drop = set()
    for _, i, j in _blocks(lines):
        drop.update(range(i, j + 1))
    kept = [ln for k, ln in enumerate(lines) if k not in drop]
    out = "\n".join(kept)
    if "__RIDER_" in out:
        raise ValueError("a __RIDER_ placeholder is left outside the rider blocks")
    return out


_RIDER_NAMES = re.compile(r"\b(_RH|_RTAR|_RDIR|_RIDER_COMPONENTS|_RIDER_ORACLE)\b")


def _skip_foreign(lines, k):
    """The index of the first line at or after k that isn't inside a whole foreign marked block starting at k."""
    while k < len(lines):
        m = _FOREIGN_MARK.fullmatch(lines[k])
        if not m or m.group(1) == "RIDER" or m.group(2) != "BEGIN":
            return k
        tag, name = m.group(1), m.group(3)
        end = "# %s-END %s" % (tag, name)
        try:
            k = lines.index(end, k + 1) + 1
        except ValueError:
            return k
    return k


def check_host_blocks(uv: str) -> list:
    """Problems with the rider blocks of a host's UV string (contract 2.4): a block whose text differs from 2.3's, a
    block that isn't at its anchor, an anchor line that isn't there exactly once. [] means the blocks are right."""
    lines = uv.split("\n")
    try:
        found = _blocks(lines)
    except ValueError as e:
        return [str(e)]
    probs = []
    inside = set()
    for _, i, j in found:
        inside.update(range(i, j + 1))
    for name, i, j in found:
        text = "\n".join(lines[i:j + 1])
        if text != RIDER_BLOCK_TEXT[name]:
            want = RIDER_BLOCK_TEXT[name].split("\n")
            got = lines[i:j + 1]
            first = next((k for k in range(max(len(want), len(got)))
                          if k >= len(want) or k >= len(got) or want[k] != got[k]), None)
            probs.append("block %s differs from contract 2.3 at its line %s" % (name, None if first is None
                                                                                   else first + 1))
        side, is_anchor, desc = ANCHORS[name]
        hits = [k for k, ln in enumerate(lines) if k not in inside and is_anchor(ln)]
        if len(hits) != 1:
            probs.append("anchor of block %s (%s) occurs %d times outside the blocks" % (name, desc, len(hits)))
            continue
        a = hits[0]
        if side == "after":
            if i == 0 or i - 1 != a:
                probs.append("block %s isn't directly after %s" % (name, desc))
        else:
            if _skip_foreign(lines, j + 1) != a:
                probs.append("block %s isn't directly before %s" % (name, desc))
    outside = [k + 1 for k, ln in enumerate(lines) if k not in inside and _RIDER_NAMES.search(ln)]
    if outside:
        probs.append("a rider name (_RH, _RTAR, _RDIR, _RIDER_COMPONENTS, _RIDER_ORACLE) is used outside the rider "
                     "blocks at line(s) %s" % outside[:5])
    if not probs:
        try:
            strip_riders(uv)
        except ValueError as e:
            probs.append(str(e))
    return probs


def insert_riders(uv: str) -> str:
    """E1b's template uv with the four blocks of contract 2.3 put at their anchors. ValueError if uv already has a
    rider marker or an anchor isn't there exactly once."""
    lines = uv.split("\n")
    if any("RIDER-BEGIN" in ln or "RIDER-END" in ln for ln in lines):
        raise ValueError("the template already has rider markers")
    at = {}
    for name in BLOCK_NAMES:
        side, is_anchor, desc = ANCHORS[name]
        hits = [k for k, ln in enumerate(lines) if is_anchor(ln)]
        if len(hits) != 1:
            raise ValueError("anchor of block %s (%s) occurs %d times" % (name, desc, len(hits)))
        at[name] = hits[0] + 1 if side == "after" else hits[0]
    for name in sorted(BLOCK_NAMES, key=lambda n: at[n], reverse=True):
        lines[at[name]:at[name]] = RIDER_BLOCK_TEXT[name].split("\n")
    return "\n".join(lines)


def _tarinfo(name, size, is_dir):
    ti = tarfile.TarInfo(name)
    ti.size = 0 if is_dir else size
    ti.mode = 0o755 if is_dir else 0o644
    ti.mtime = 0
    ti.uid = ti.gid = 0
    ti.uname = ti.gname = ""
    ti.type = tarfile.DIRTYPE if is_dir else tarfile.REGTYPE
    return ti


def build_bundle(read: Callable[[str], bytes]) -> bytes:
    """The rider bundle: a USTAR tar of BUNDLE_FILES (contract 2.5). read(path) -> the file's bytes, for each repository
    path in the table. Production passes a reader of git blobs at the bake commit; tests pass a reader of working-tree
    files with LF endings. CRLF bytes are refused. Directory entries come first (mode 0o755), then the files in the
    table's order (mode 0o644), all with mtime 0, uid and gid 0 and empty user and group names, so the same inputs
    give the same bytes on any machine."""
    buf = io.BytesIO()
    with tarfile.TarFile(fileobj=buf, mode="w", format=tarfile.USTAR_FORMAT) as tf:
        for d in BUNDLE_DIRS:
            tf.addfile(_tarinfo(d, 0, True))
        for src, dest in BUNDLE_FILES:
            data = b"" if src is None else read(src)
            if not isinstance(data, (bytes, bytearray)):
                raise TypeError("the reader returned %s for %s, not bytes" % (type(data).__name__, src))
            data = bytes(data)
            if b"\r\n" in data:
                raise ValueError("%s has CRLF line endings; the bundle holds LF text only" % src)
            tf.addfile(_tarinfo(dest, len(data), False), io.BytesIO(data))
    return buf.getvalue()


def bundle_sha256(tar: bytes) -> str:
    """SHA-256 of the uncompressed tar, as E1b's package_sha256."""
    return hashlib.sha256(bytes(tar)).hexdigest()


def bundle_b64(tar: bytes) -> str:
    """What the unpack block decodes: base64 of gzip.compress(tar, compresslevel=9, mtime=0), ASCII."""
    return base64.b64encode(gzip.compress(bytes(tar), compresslevel=9, mtime=0)).decode("ascii")


def bundle_members(tar: bytes) -> dict:
    """{path in the tar: bytes} for a bundle's files (directories left out). For tests and checks."""
    out = {}
    with tarfile.open(fileobj=io.BytesIO(bytes(tar)), mode="r:") as tf:
        for m in tf.getmembers():
            if m.isfile():
                out[m.name] = tf.extractfile(m).read()
    return out


def worktree_reader(root) -> Callable[[str], bytes]:
    """A reader of working-tree files under root, CRLF turned into LF (as a checkout with autocrlf would differ).
    For tests and local checks only; a bake reads git blobs."""
    from pathlib import Path
    base = Path(root)

    def read(path):
        return (base / path).read_bytes().replace(b"\r\n", b"\n")

    return read


# ------------------------------------------------------------------------------------------
# The riders' freeze record and the neutrality verdict (riders/PRESPEC.md sections 5 and 8). Pure, like the rest of
# this file: every git or file read goes through a reader the caller passes.
RIDERS_PRESPEC = "experiments/e1b_replication/riders/PRESPEC.md"
REGISTERED_PATH = "experiments/e1b_replication/REGISTERED.json"      # contract 4.2; names riders/PRESPEC.md's SHA
DEVIATIONS_PATH = "experiments/e1b_replication/DEVIATIONS.md"        # its PIN rows move a pin after the freeze
GATE_PATH = "experiments/e1b_replication/riders/neutrality_gate.py"
ANALYZE_HQ_PATH = "experiments/e1b_replication/riders/analyze_hq.py"
RIDERS_PINNED = (
    "experiments/e1b_replication/probe/check_pairs.py",
    "experiments/e1b_replication/probe/pa.py",
    "experiments/e1b_replication/probe/pa_pairs.json",
    "experiments/e1b_replication/riders/analyze_hq.py",
    "experiments/e1b_replication/riders/check_prompts.py",
    "experiments/e1b_replication/riders/host.py",
    "experiments/e1b_replication/riders/hq.py",
    "experiments/e1b_replication/riders/hq_prompts.json",
    "experiments/e1b_replication/riders/neutrality_gate.py",
    "experiments/e1b_replication/riders/rider_bundle.py",
    "experiments/fr_logging_v2/callback_draft.py",
    "experiments/fr_logging_v2/grpo_stats.py",
    "experiments/fr_logging_v2/trl_facts.py",
)
ZERO_PIN = "0" * 64
FIXTURE_KEY = "synthetic_fixture"
_FENCE = re.compile(r"^[ ]{0,3}```[ \t]*([^\s`]*)[ \t]*$")
_PIN_LINE = re.compile(r"([0-9a-f]{64})  (\S+)")
_PIN_ROW = re.compile(r"PIN (?P<path>\S+) (?P<old>[0-9a-f]{64}) (?P<new>[0-9a-f]{64}) (?P<date>\d{4}-\d{2}-\d{2}) "
                      r"(?P<why>\S.*)")
_REG_KEYS = ("commit", "date", "prespec_sha256", "riders_prespec_sha256")
_DRAFT = re.compile(r"\bDRAFT\b")
_HEX64 = re.compile(r"[0-9a-f]{64}")


def lf_sha256(data: bytes) -> str:
    """SHA-256 of data with CRLF turned into LF: the pins' hash, as the launchers' lf_sha computes it."""
    return hashlib.sha256(bytes(data).replace(b"\r\n", b"\n")).hexdigest()


def fenced_blocks(text: str, info: str) -> list:
    """The bodies (lists of lines) of the ``` blocks whose info string is exactly info (K-judge's reader, the same
    rule as e1b_repl_registry.fenced_blocks)."""
    blocks, cur, cur_info = [], None, None
    for ln in text.replace("\r\n", "\n").split("\n"):
        m = _FENCE.match(ln)
        if cur is None:
            if m:
                cur, cur_info = [], m.group(1)
            continue
        if m and m.group(1) == "":
            if cur_info == info:
                blocks.append(cur)
            cur, cur_info = None, None
            continue
        cur.append(ln)
    return blocks


def parse_riders_pins(text: str):
    """riders/PRESPEC.md's single ```pins block -> ({path: 64 hex}, problems). Each line is '<64 hex>  <path>', and
    the paths must be RIDERS_PINNED exactly. A zero line (not filled yet) parses here; riders_freeze_problems
    refuses it."""
    blocks = fenced_blocks(text, "pins")
    if len(blocks) != 1:
        return {}, ["riders/PRESPEC.md holds %d ```pins blocks, not exactly one (section 8)" % len(blocks)]
    pins, probs = {}, []
    for ln in blocks[0]:
        if not ln.strip():
            continue
        m = _PIN_LINE.fullmatch(ln.rstrip())
        if not m:
            probs.append("malformed pin line in riders/PRESPEC.md: %r" % ln[:100])
        elif m.group(2) in pins:
            probs.append("pinned twice in riders/PRESPEC.md: %s" % m.group(2))
        else:
            pins[m.group(2)] = m.group(1)
    missing = [p for p in RIDERS_PINNED if p not in pins]
    extra = sorted(p for p in pins if p not in RIDERS_PINNED)
    if missing:
        probs.append("riders/PRESPEC.md's pins block lacks %s" % ", ".join(missing))
    if extra:
        probs.append("riders/PRESPEC.md's pins block holds file(s) its section 8 doesn't list: %s" % ", ".join(extra))
    return pins, probs


def _valid_date(s: str) -> bool:
    from datetime import datetime
    try:
        datetime.strptime(s, "%Y-%m-%d")
        return True
    except (TypeError, ValueError):
        return False


def read_registered(raw: bytes) -> dict:
    """REGISTERED.json's bytes -> dict, held to the form e1b_repl_registry.read_registered holds it to: exactly the
    keys commit (40 hex), date (YYYY-MM-DD), prespec_sha256 and riders_prespec_sha256 (64 hex). ValueError
    otherwise."""
    import json
    try:
        d = json.loads(bytes(raw).decode("utf-8"))
    except (UnicodeDecodeError, ValueError) as e:
        raise ValueError("REGISTERED.json isn't JSON: %s" % str(e)[:100]) from None
    if not isinstance(d, dict) or sorted(d) != sorted(_REG_KEYS):
        raise ValueError("REGISTERED.json must hold exactly the keys %s" % ", ".join(_REG_KEYS))
    if not (isinstance(d["commit"], str) and re.fullmatch(r"[0-9a-f]{40}", d["commit"])):
        raise ValueError("REGISTERED.json's commit is not a full 40-hex commit id")
    if not (isinstance(d["date"], str) and re.fullmatch(r"\d{4}-\d{2}-\d{2}", d["date"]) and _valid_date(d["date"])):
        raise ValueError("REGISTERED.json's date is not YYYY-MM-DD")
    for k in ("prespec_sha256", "riders_prespec_sha256"):
        if not (isinstance(d[k], str) and _HEX64.fullmatch(d[k])):
            raise ValueError("REGISTERED.json's %s is not a 64-hex SHA-256" % k)
    return d


def pin_rows(text) -> list:
    """The PIN rows of DEVIATIONS.md -> [(path, old, new)], in file order, read as e1b_repl_registry.pin_deviations
    reads them: "PIN <path> <old 64 hex> <new 64 hex> <YYYY-MM-DD> <reason>" inside ```pins-deviation blocks. A row
    outside its block, or a malformed one, raises ValueError (a misplaced row is never ignored)."""
    if not text:
        return []
    rows = [ln.strip() for b in fenced_blocks(text, "pins-deviation") for ln in b if ln.strip()]
    if any(not r.startswith("PIN ") for r in rows):
        raise ValueError("a ```pins-deviation block in DEVIATIONS.md holds a line that is not a PIN row")
    every = sum(1 for ln in text.replace("\r\n", "\n").split("\n") if ln.strip().startswith("PIN "))
    if every != len(rows):
        raise ValueError("DEVIATIONS.md holds a PIN row outside a ```pins-deviation block")
    out = []
    for r in rows:
        m = _PIN_ROW.fullmatch(r)
        if not m or not _valid_date(m.group("date")):
            raise ValueError("malformed PIN row in DEVIATIONS.md: %r" % r[:100])
        out.append((m.group("path"), m.group("old"), m.group("new")))
    return out


def riders_freeze_problems(head: Callable, at: Callable, work: Callable, self_path=None, self_bytes=None):
    """riders/PRESPEC.md section 8, checked -> (problems, info). [] means the riders' freeze holds.

    Readers: head(path) -> the bytes committed at HEAD, or None; at(commit, path) -> the bytes at that commit, or
    None; work(path) -> the working-tree bytes, or None. The checks: riders/PRESPEC.md is committed at HEAD with no
    DRAFT line; REGISTERED.json at HEAD is well formed and its riders_prespec_sha256 is riders/PRESPEC.md's LF
    SHA-256 at HEAD and at REGISTERED.json's commit; the single ```pins block pins exactly RIDERS_PINNED; after
    DEVIATIONS.md's PIN rows for those files (each must start from the pin in force), every pin is filled and equals
    its file's LF SHA-256 in the working tree and at HEAD. With self_path, the running script's own bytes
    (self_bytes) must equal self_path's pin too.

    info: {"riders_prespec_sha256", "freeze_commit", "pins" (after the PIN rows), "pin_rows", "gate_pin"}."""
    probs = []
    info = {"riders_prespec_sha256": None, "freeze_commit": None, "pins": {}, "pin_rows": 0, "gate_pin": None}
    ps = head(RIDERS_PRESPEC)
    if ps is None:
        return ["%s is not committed at HEAD, so the riders aren't frozen (contract 8)" % RIDERS_PRESPEC], info
    text = bytes(ps).replace(b"\r\n", b"\n").decode("utf-8", "replace")
    digest = lf_sha256(ps)
    info["riders_prespec_sha256"] = digest
    if _DRAFT.search(text):
        probs.append("riders/PRESPEC.md at HEAD still holds a DRAFT line (contract 1, 8)")
    reg_raw = head(REGISTERED_PATH)
    if reg_raw is None:
        probs.append("%s is not committed at HEAD, so there is no freeze commit (contract 8 step 5)" % REGISTERED_PATH)
    else:
        try:
            reg = read_registered(reg_raw)
        except ValueError as e:
            reg = None
            probs.append("REGISTERED.json at HEAD: %s" % e)
        if reg is not None:
            info["freeze_commit"] = reg["commit"]
            if reg["riders_prespec_sha256"] != digest:
                probs.append("riders/PRESPEC.md at HEAD isn't the registered one (REGISTERED.json's "
                             "riders_prespec_sha256)")
            fz = at(reg["commit"], RIDERS_PRESPEC)
            if fz is None or lf_sha256(fz) != reg["riders_prespec_sha256"]:
                probs.append("riders/PRESPEC.md at the freeze commit %s isn't the registered one" % reg["commit"][:12])
    pins, pp = parse_riders_pins(text)
    probs += pp
    dev = head(DEVIATIONS_PATH)
    try:
        rows = [r for r in pin_rows(None if dev is None else bytes(dev).decode("utf-8", "replace")) if r[0] in pins]
    except ValueError as e:
        rows = []
        probs.append("DEVIATIONS.md at HEAD: %s" % e)
    eff = dict(pins)
    for path, old, new in rows:
        if eff[path] != old:
            probs.append("the PIN row for %s doesn't start from the pin in force %s" % (path, eff[path][:16]))
        else:
            eff[path] = new
    info.update(pins=eff, pin_rows=len(rows), gate_pin=eff.get(GATE_PATH))
    for path in RIDERS_PINNED:
        want = eff.get(path)
        if want is None:
            continue                                   # reported by parse_riders_pins
        if want == ZERO_PIN:
            probs.append("%s's pin is not filled" % path)
            continue
        w = work(path)
        if w is None or lf_sha256(w) != want:
            probs.append("%s in the working tree differs from its pin" % path)
        h = head(path)
        if h is None or lf_sha256(h) != want:
            probs.append("%s at HEAD differs from its pin" % path)
    if self_path is not None:
        want = eff.get(self_path)
        if want in (None, ZERO_PIN) or self_bytes is None or lf_sha256(self_bytes) != want:
            probs.append("the running %s isn't the pinned one" % self_path)
    return probs, info


def neutrality_problems(nv, bundle_sha256, gate_pin, gate_at_commit, riders_prespec_sha256=None) -> list:
    """Why a launcher must refuse a neutrality verdict (contract 6; riders/PRESPEC.md sections 5 and 8). [] means it
    may launch on it.

    nv: runs/e1b_repl/neutrality.json as read. bundle_sha256: this launch's rider bundle. gate_pin:
    neutrality_gate.py's pin in riders/PRESPEC.md at HEAD (riders_freeze_problems' info["gate_pin"]).
    gate_at_commit: neutrality_gate.py's LF SHA-256 at the launch commit, or None when it isn't committed there.
    riders_prespec_sha256: REGISTERED.json's, to compare with the one the gate recorded (optional).

    A verdict passes only when it is PASS with healthy riders for this bundle, isn't a synthetic fixture's, and was
    written by the pinned gate: its gate_sha256 is the gate's pin, and the gate at the launch commit is that pin."""
    if not isinstance(nv, dict):
        return ["no readable neutrality verdict"]
    probs = []
    if FIXTURE_KEY in nv:
        probs.append("the verdict is a synthetic fixture's")
    if nv.get("verdict") != "PASS":
        probs.append("the verdict is %r, not PASS" % (nv.get("verdict"),))
    if nv.get("riders_healthy") is not True:
        probs.append("riders_healthy is not true")
    if not bundle_sha256 or nv.get("bundle_sha256") != bundle_sha256:
        probs.append("its bundle_sha256 is not this launch's")
    if not (isinstance(gate_pin, str) and _HEX64.fullmatch(gate_pin)) or gate_pin == ZERO_PIN:
        probs.append("neutrality_gate.py's pin in riders/PRESPEC.md is missing or not filled")
    else:
        if nv.get("gate_sha256") != gate_pin:
            probs.append("it was written by a neutrality_gate.py whose LF SHA-256 isn't the pinned one")
        if gate_at_commit != gate_pin:
            probs.append("neutrality_gate.py at the launch commit isn't the pinned one")
    if riders_prespec_sha256 is not None and nv.get("riders_prespec_sha256") != riders_prespec_sha256:
        probs.append("it names another riders/PRESPEC.md than the registered one")
    return probs
