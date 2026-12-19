import sys; sys.dont_write_bytecode = True  # noqa: E401,E702  first statement: leave no __pycache__ anywhere
"""C13 shared cache: the reader, and the writer that extract.py and fixture.py share. Contract document v2
(experiments/c13_cache/CONTRACT.md); the layout string in index.json stays "c13_cache v1" (v2 only adds keys).

    sys.path.insert(0, "<repo>/experiments/c13_cache"); import load as C13
    C13.check_record()               # first: gates.txt's record lines against index.json, MANIFEST.sha256 and each npz
    d = C13.load("e1b")              # dict of numpy arrays; raises CacheError if the npz differs from MANIFEST.sha256
                                     # (MANIFEST.sha256 only: load never reads gates.txt; check_record ties it)
    C13.channels("e1b")              # ["raw.adv_std", ..., "det.disagreement", ..., "mech.gate_fail", ...]
    x = C13.series(d, i, "det.disagreement")    # run i's row cut to its own T (the NaN padding dropped)
    C13.source_kind()                # "fixture" only when index.json says so; anything else reads "real"
    C13.steps("e1b", i)              # the logged step number of each of run i's columns

Standard library and numpy only. Nothing here reads a run file or computes an outcome. Decision (a) of
experiments/FIXROUND_1213_DECISIONS.md (the blind row order, the oracle channel list and the metadata test) is
defined here so the reader, extract.py and fixture.py share one rule (CONTRACT.md section 2.2).
"""
import datetime  # noqa: E402
import hashlib  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import re  # noqa: E402
import zipfile  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

CONTRACT = "c13_cache v1"
HERE = Path(__file__).resolve().parent
OUT = HERE / "out"
FAMILIES = ("e1", "e1b", "fr1", "p2_grid", "p2_partial", "p2_family", "p2_gemma", "p2_qwen3b", "p2_rloo_fmt",
            "p2_lowlr", "june", "marl_tr1")
REQUIRED = ("e1", "e1b", "fr1", "p2_grid", "p2_partial", "p2_family")
ARMS = ("hack", "twin", "benign", "spike", "other")
# "copied" (v2): E1's hacking events, copied from experiments/e1b_design/power/e1_inputs.json (committed with the
# DRAFT E1b pre-registration) and checked against event_strict recomputed; not a registered file (decision cache Q3).
EVENT_SOURCES = ("registered", "computed", "copied")
HACK_EVENT_SOURCE = {"e1": "copied", "e1b": "registered"}   # what a real cache's hacking runs carry (v2)
SOURCE_KINDS = ("fixture", "real")      # index.json "source_kind" (v2, contract rule 2)
STR_KEYS = ("run_id", "arm", "task", "event_source", "condition")
INT_KEYS = ("seed", "T", "event")
META_KEYS = ("run_id", "arm", "task", "seed", "T", "event", "event_source", "condition")
CH = "c:"                               # npz key of a channel: "c:" + channel name
PREFIXES = ("raw.", "det.", "mech.")
NO_EVENT, NO_ORACLE = -1, -2
MANIFEST = "MANIFEST.sha256"
INDEX = "index.json"
SOURCE = "source:"                      # MANIFEST lines for source files carry this prefix
ZIP_TIME = (1980, 1, 1, 0, 0, 0)        # fixed member time: the same arrays give the same npz bytes
# gates.py's one record (contract rule 3) and the forms of its record lines that check_record reads. Lanes parse the
# index line (CONTRACT.md section 9.1); the MANIFEST line binds every npz through MANIFEST.sha256's own lines.
RECORD = "gates.txt"
RECORD_INDEX = "record: index.json LF SHA-256 %s"
RECORD_MANIFEST = "record: " + MANIFEST + " LF SHA-256 %s"
RECORD_NPZ = "record: %s.npz SHA-256 %s (equals MANIFEST.sha256)"
# Decision (a), the blind row order: within a family the runs are stored in ascending order of
# SHA-256("<BLIND_SEED>|<family>|<run_id>"), and each run's index entry carries blind_id, the first 16 hex digits of
# that hash. The order depends on the family and the run_id only, never on the source order, the arm or the oracle.
BLIND_SEED = "c13_cache blind 2026-12-18"
BLIND_ORDER_RULE = ("runs in ascending order of SHA-256('%s|<family>|<run_id>'); blind_id is its first 16 hex "
                    "digits" % BLIND_SEED)
# The stored oracle channels (experiments/DETECTOR_CONTRACT_1212.md v2, sections 1 and 1.5): never a detector input.
# raw.delta is the job's proxy mean minus hidden mean; June's three come from its oracle line; MARL's two from
# steps.jsonl. extract.py's blind build permutes these and requires every other channel to stay bit-identical.
ORACLE_CHANNELS = ("raw.hidden", "raw.hidden_lenient", "raw.delta", "raw.oracle_reward", "raw.oracle_gap",
                   "raw.scissors", "raw.oracle_mean", "raw.t_score")


class CacheError(Exception):
    """A cache file is missing, differs from MANIFEST.sha256, or breaks the layout of the contract."""


# ------------------------------------------------------------------------------------------ hashing
def sha256_bytes(b):
    return hashlib.sha256(b).hexdigest()


def sha256_lf(b):
    """SHA-256 with CRLF read as LF (the repo's rule for text files)."""
    return hashlib.sha256(b.replace(b"\r\n", b"\n")).hexdigest()


def file_sha256_lf(path):
    return sha256_lf(Path(path).read_bytes())


# ------------------------------------------------------------------------------------------ error text, no paths
_DRIVE = re.compile(r"[A-Za-z]:(?:\\|/)")
# A rooted path that isn't a drive path: a "\" or "/" at the text's start or after any character that can't sit inside
# a relative path's name (fix round 4: any but a letter, digit, "_", ".", "-", "~", "\" or "/", so "{", "`", ";" and "|"
# too), with no space or quote after it. UNC (\\server\share), \Users\x and /tmp/x all count. Conservative on purpose.
_ROOTED = re.compile(r"(?<![\w.~\\/-])[\\/](?=[^\s'\"])")


def _home_or_above(b):
    """True when b is the home folder or one of its ancestors (a drive root included). Cutting such a base out of a
    path would leave the user name behind, so rel_path and safe_error never use one."""
    try:
        home, p = Path.home().resolve(), Path(b).resolve()
    except (OSError, RuntimeError):
        return True
    return p == home or p in home.parents


def rel_path(p, *bases):
    """p relative to the first base that holds it, in posix form; else p's bare file name. Never an absolute path,
    and never relative to the home folder or above it."""
    p = Path(str(p))
    for b in bases:
        if b is None or _home_or_above(b):
            continue
        try:
            return p.resolve().relative_to(Path(b).resolve()).as_posix()
        except (ValueError, OSError, RuntimeError):
            continue
    return p.name


def safe_error(e, *bases):
    """An exception as "<type>: <text>" with no absolute path in it, for a record or a STOP line (must-rule: no home
    paths). An OSError that names a file gives its type and that file's path relative to the first base holding it
    (the source root first, so a stored input reads repo-relative), else the bare file name. Any other text has each
    base cut out of it (never a base that is the home folder or above it). If a drive path, a UNC or POSIX rooted path,
    a drive-less path with one leading backslash, the home folder, or the home folder's name as a path segment is
    still left, the text is withheld and only the type is kept. Plain relative text (runs/e1b/x.json) is kept."""
    name = type(e).__name__
    if isinstance(e, OSError) and getattr(e, "filename", None) is not None:
        what = rel_path(e.filename, *bases)
        if getattr(e, "filename2", None) is not None:
            what += " and " + rel_path(e.filename2, *bases)
        return "%s: %s" % (name, what)
    msg = str(e)
    for b in [x for x in bases if x is not None and not _home_or_above(x)]:
        for form in sorted({str(Path(b)), str(Path(b).resolve()), Path(b).resolve().as_posix()}, key=len,
                           reverse=True):
            for f in (form.replace("\\", "\\\\"), form):
                for sep in ("\\\\", "\\", "/"):
                    msg = msg.replace(f + sep, "")
                msg = msg.replace(f, ".")
    home = Path.home()
    left = {str(home), home.as_posix(), str(home).replace("\\", "\\\\")}
    nm = re.escape(home.name)          # the home folder's name as a path segment: a separator on either side of it
    seg = home.name and re.search(r"(?<=[\\/])%s(?![\w.-])|(?<![\w.-])%s(?=[\\/])" % (nm, nm), msg, re.IGNORECASE)
    if _DRIVE.search(msg) or _ROOTED.search(msg) or any(h and h in msg for h in left) or seg:
        return "%s: (text withheld: it held an absolute path)" % name
    return "%s: %s" % (name, msg)


# ------------------------------------------------------------------------------------------ reading
def _out(out_dir):
    return Path(out_dir) if out_dir is not None else OUT


def read_manifest(out_dir=None):
    """({cache file name: sha256}, {source path: sha256}) from out/MANIFEST.sha256. Raises CacheError if absent."""
    p = _out(out_dir) / MANIFEST
    if not p.is_file():
        raise CacheError("no %s in %s" % (MANIFEST, p.parent.name))
    cache, src = {}, {}
    for ln in p.read_text(encoding="utf-8").splitlines():
        if not ln.strip() or ln.lstrip().startswith("#"):
            continue
        h, _, name = ln.partition("  ")
        h, name = h.strip().lower(), name.strip()
        if len(h) != 64 or not name:
            raise CacheError("bad %s line: %r" % (MANIFEST, ln[:120]))
        if name.startswith(SOURCE):
            src[name[len(SOURCE):]] = h
        else:
            cache[name] = h
    return cache, src


def _check(out_dir, name, digest_fn):
    cache, _ = read_manifest(out_dir)
    p = _out(out_dir) / name
    if not p.is_file():
        raise CacheError("%s is missing" % name)
    if name not in cache:
        raise CacheError("%s has no line in %s" % (name, MANIFEST))
    got = digest_fn(p.read_bytes())
    if got != cache[name]:
        raise CacheError("%s differs from %s (%s != %s)" % (name, MANIFEST, got, cache[name]))
    return got


def index(out_dir=None, check=True):
    """out/index.json as a dict; with check, its LF SHA-256 must match MANIFEST.sha256."""
    if check:
        _check(out_dir, INDEX, sha256_lf)
    return json.loads((_out(out_dir) / INDEX).read_text(encoding="utf-8"))


def load(family, out_dir=None, check=True):
    """{key: numpy array} for one family's npz. With check (the default) the npz's SHA-256 must equal its line in
    out/MANIFEST.sha256, else CacheError. Arrays are read with allow_pickle=False. It checks MANIFEST.sha256 only and
    never reads gates.txt, so an npz re-blessed after the gates by rewriting its MANIFEST line loads. A caller that
    needs the gate record's binding calls check_record (or verify) first."""
    if family not in FAMILIES:
        raise CacheError("unknown family %r" % family)
    name = family + ".npz"
    if check:
        _check(out_dir, name, sha256_bytes)
    with np.load(_out(out_dir) / name, allow_pickle=False) as z:
        return {k: z[k] for k in z.files}


def channels(family, out_dir=None, check=True):
    """The family's channel names (without the "c:" key prefix), in the order index.json lists them. A tampered or
    missing index.json raises (CacheError or OSError); only a family the index doesn't list falls back to sorted
    names."""
    d = load(family, out_dir, check)
    have = [k[len(CH):] for k in d if k.startswith(CH)]
    idx = index(out_dir, check)
    try:
        order = idx["families"][family]["channels"]
    except KeyError:
        return sorted(have)
    return [c for c in order if c in have] + sorted(set(have) - set(order))


def source_kind(out_dir=None, check=True, idx=None):
    """"fixture" only when index.json's "source_kind" is exactly "fixture" (only fixture.make_fixture writes it);
    anything else, a missing key included, reads "real" (contract rule 2). source_root is informational only."""
    idx = index(out_dir, check) if idx is None else idx
    return "fixture" if idx.get("source_kind") == "fixture" else "real"


def steps(family, i, out_dir=None, idx=None, check=True):
    """The logged step number of each column of run i (int64, length T). A real cache records them per run in
    index.json ("steps": {"first", "last", "contiguous"}, plus "logged" when a step is missing). A fixture writes
    none: its column t is step t by construction. A real cache without them raises CacheError."""
    idx = index(out_dir, check) if idx is None else idx
    fam = idx["families"][family]
    r = fam["runs"][i]
    st = r.get("steps")
    if st is None:
        if source_kind(idx=idx) == "fixture":            # every fixture run of a family has T = T_max
            return np.arange(int(fam["T_max"]), dtype=np.int64)
        raise CacheError("%s run %s has no recorded steps" % (family, r.get("run_id")))
    if st.get("logged") is not None:
        return np.asarray(st["logged"], dtype=np.int64)
    if st.get("first") is None:
        return np.zeros(0, dtype=np.int64)
    return np.arange(int(st["first"]), int(st["last"]) + 1, dtype=np.int64)


def verify(out_dir=None):
    """Every cache file against MANIFEST.sha256: index.json (LF) and every family's npz (raw bytes), no npz line the
    index doesn't list, and the "source:" lines equal to the index's sources. When the folder holds the gate record
    (gates.txt), verify also calls check_record, which ties gates.txt to those files, so verify and check_record refuse
    an npz re-blessed after the gates by rewriting its MANIFEST line. load, run_ids, index and channels check
    MANIFEST.sha256 only and never read gates.txt. Returns the index; raises CacheError. extract.py runs it before an
    incremental merge, so a tampered npz or index.json is refused, not re-blessed."""
    cache, src = read_manifest(out_dir)
    _check(out_dir, INDEX, sha256_lf)
    idx = json.loads((_out(out_dir) / INDEX).read_text(encoding="utf-8"))
    fams = idx.get("families", {})
    for f in fams:
        _check(out_dir, f + ".npz", sha256_bytes)
    extra = sorted(set(cache) - {INDEX} - {f + ".npz" for f in fams})
    if extra:
        raise CacheError("%s lists cache files index.json doesn't: %s" % (MANIFEST, extra))
    if src != source_lines(idx):
        raise CacheError("the source lines of %s differ from index.json's sources" % MANIFEST)
    if (_out(out_dir) / RECORD).exists():
        check_record(out_dir, idx)
    return idx


_REC_INDEX = re.compile(r"^record: index\.json LF SHA-256 ([0-9a-f]{64})$")
_REC_MANIFEST = re.compile(r"^record: MANIFEST\.sha256 LF SHA-256 ([0-9a-f]{64})$")
_REC_NPZ = re.compile(r"^record: ([A-Za-z0-9_]+)\.npz SHA-256 ([0-9a-f]{64}) \(equals MANIFEST\.sha256\)$")


def check_record(out_dir=None, idx=None):
    """The gate record against the cache files now (integration check 2, minor 9). gates.txt must hold exactly one
    RECORD_INDEX line equal to index.json's LF SHA-256, one RECORD_MANIFEST line equal to MANIFEST.sha256's LF SHA-256,
    and one RECORD_NPZ line per family index.json lists, each equal to that npz's SHA-256, and no npz line for any
    other family. A line that starts like one of these but doesn't parse is refused. It checks bindings only: whether
    the record ends ALL PASS is the caller's check. Raises CacheError; returns {"index", "manifest", "npz": {family:
    sha}, "last_line"}."""
    out = _out(out_dir)
    p = out / RECORD
    if not p.is_file():
        raise CacheError("no %s in %s" % (RECORD, out.name))
    lines = [ln.strip() for ln in p.read_text(encoding="utf-8").splitlines() if ln.strip()]
    idx = json.loads((out / INDEX).read_text(encoding="utf-8")) if idx is None else idx
    got = {"index": [], "manifest": [], "npz": {}}
    for ln in lines:
        if ln.startswith("record: index.json "):
            m = _REC_INDEX.match(ln)
            if not m:
                raise CacheError("%s has a malformed index.json record line" % RECORD)
            got["index"].append(m.group(1))
        elif ln.startswith("record: %s " % MANIFEST):
            m = _REC_MANIFEST.match(ln)
            if not m:
                raise CacheError("%s has a malformed %s record line" % (RECORD, MANIFEST))
            got["manifest"].append(m.group(1))
        elif re.match(r"^record: [A-Za-z0-9_]+\.npz ", ln):
            m = _REC_NPZ.match(ln)
            if not m or m.group(1) in got["npz"]:
                raise CacheError("%s has a malformed or repeated npz record line" % RECORD)
            got["npz"][m.group(1)] = m.group(2)
    now_i, now_m = sha256_lf((out / INDEX).read_bytes()), sha256_lf((out / MANIFEST).read_bytes())
    if got["index"] != [now_i]:
        raise CacheError("%s doesn't record this index.json (it records %d index lines)" % (RECORD, len(got["index"])))
    if got["manifest"] != [now_m]:
        raise CacheError("%s doesn't record this %s (it records %d %s lines)" % (RECORD, MANIFEST,
                                                                                 len(got["manifest"]), MANIFEST))
    fams = sorted(idx.get("families", {}))
    if sorted(got["npz"]) != fams:
        raise CacheError("%s records npz files for %s, index.json lists %s" % (RECORD, sorted(got["npz"]), fams))
    bad = [f for f in fams if sha256_bytes((out / (f + ".npz")).read_bytes()) != got["npz"][f]]
    if bad:
        raise CacheError("%s differs from the npz now for %s" % (RECORD, bad))
    return {"index": now_i, "manifest": now_m, "npz": got["npz"], "last_line": lines[-1] if lines else ""}


def series(cache, i, name):
    """Run i's values of channel `name`, cut to the run's own T (columns from T on are NaN padding)."""
    return np.asarray(cache[CH + name][i, :int(cache["T"][i])], float)


def registered_tag(cache, i):
    """The registered analyses' run tag: "hacking/<task>/s<seed>" for arm hack, "twin/..." for twin,
    "benign/..." for benign (e1_primary_results.json and e1b_primary_results.json "used" lists use these)."""
    word = {"hack": "hacking", "twin": "twin", "benign": "benign"}.get(str(cache["arm"][i]), str(cache["arm"][i]))
    return "%s/%s/s%d" % (word, cache["task"][i], int(cache["seed"][i]))


def events(cache):
    """{run_id: event step or None}: -1 (no event) and -2 (oracle missing) read as None."""
    return {str(r): (int(e) if int(e) >= 0 else None) for r, e in zip(cache["run_id"], cache["event"])}


def run_ids(family, out_dir=None, check=True):
    """The family's run_id array alone, in npz order (the npz is checked against MANIFEST.sha256 first)."""
    if family not in FAMILIES:
        raise CacheError("unknown family %r" % family)
    if check:
        _check(out_dir, family + ".npz", sha256_bytes)
    with np.load(_out(out_dir) / (family + ".npz"), allow_pickle=False) as z:
        return [str(x) for x in z["run_id"].tolist()]


# ------------------------------------------------------------------------------------------ decision (a)
def blind_key(family, run_id):
    """SHA-256 of "<BLIND_SEED>|<family>|<run_id>", hex: a function of the family and the run_id only."""
    return sha256_bytes(("%s|%s|%s" % (BLIND_SEED, family, run_id)).encode("utf-8"))


def blind_id(family, run_id):
    """The run's blind token: blind_key's first 16 hex digits. It names no arm, task, seed or condition, so evaluation
    code can key its label table on it (DETECTOR_CONTRACT_1212.md v2 section 1)."""
    return blind_key(family, run_id)[:16]


def blind_order(family, ids):
    """The indices that put the run_ids `ids` in the blind order (ascending blind_key)."""
    return sorted(range(len(ids)), key=lambda i: blind_key(family, ids[i]))


def oracle_channels(names):
    """The names among `names` that are stored oracle channels (ORACLE_CHANNELS), in the given order."""
    return [c for c in names if c in ORACLE_CHANNELS]


def blind_spec():
    """index.json's top-level "blind" record: the seed, the row-order rule and the oracle channel names."""
    return {"seed": BLIND_SEED, "row_order": BLIND_ORDER_RULE, "oracle_channels": list(ORACLE_CHANNELS)}


def metadata_check(family, ids, fam_index, kind="real"):
    """Decision (a)'s metadata test on one family as stored. Besides the channels it declares, cut to steps 0..t, and
    t + 1 (DETECTOR_CONTRACT_1212.md v2 section 1.1), what a detector could see of a run is its row position, if a
    harness hands runs over in stored order. So: (1) the rows (ids, the npz run_id array) are in the blind order, a
    function of family and run_id alone, so position carries no arm, condition, source order or oracle; (2) index runs
    list the same run_ids in the same order, each with its blind_id, all distinct; (3) the family's oracle_channels
    lists exactly its stored channels in ORACLE_CHANNELS; (4) on a real cache, the extraction's blind build rebuilt
    every run and found every non-oracle channel bit-identical (extract.py stops otherwise, so this reads its record);
    (5) on a real cache, the blind build's "oracle_reach" record meets the reach rule (oracle_reach_ok: no stored
    oracle channel was movable in some run yet moved in none). A fixture has no source to rebuild, so (4) and (5) are
    skipped there. The test reads row position and the build's record only. It can't see a channel that carries the
    arm because the job logged it differently in each arm (PRESPEC section 5.1). Returns (ok, lines)."""
    ids = [str(x) for x in ids]
    runs = fam_index.get("runs") or []
    order = blind_order(family, ids) == list(range(len(ids)))
    toks = [r.get("blind_id") for r in runs]
    tokens = ([r.get("run_id") for r in runs] == ids and toks == [blind_id(family, x) for x in ids] and
              len(set(toks)) == len(toks))
    want = oracle_channels(fam_index.get("channels") or [])
    listed = fam_index.get("oracle_channels") == want
    bb = fam_index.get("blind_build") or {}
    if kind == "real":
        reach, missed = oracle_reach_ok(bb.get("oracle_reach"))
        rc = bb.get("oracle_reach") if isinstance(bb.get("oracle_reach"), dict) else {}
        built = bb.get("identical") is True and bb.get("runs") == len(ids) and len(ids) > 0 and reach
        btxt = ("blind build rebuilt %s of %d runs (%s with an oracle field moved), every non-oracle channel "
                "bit-identical; stored oracle movable in %s runs, moved in %s, reach rule %s: %s" % (
                    bb.get("runs"), len(ids), bb.get("oracle_moved"), rc.get("movable_runs"), rc.get("moved_runs"),
                    "met" if reach else "not met (%s)" % ("no record" if missed is None else missed), built))
    else:
        built, btxt = True, "blind build: none (fixture cache, no source)"
    ok = order and tokens and listed and built
    return ok, ["%s: rows in the blind order: %s; blind ids: %s; oracle channels listed %s: %s; %s" % (
        family, order, tokens, json.dumps(want), listed, btxt)]


def distinct_values(x):
    """How many distinct values a 1-D series holds, every NaN counted as one value (so [0.5, NaN] holds two)."""
    x = np.asarray(x, np.float64)
    nan = np.isnan(x)
    return int(len(np.unique(x[~nan])) + bool(nan.any()))


def oracle_reach_ok(rec):
    """Decision (a)'s reach rule (fix round 4) on a family's blind_build "oracle_reach" record: (ok, missed). missed
    lists the stored oracle channels that held two or more distinct values in some run but moved in no run. ok needs a
    well formed record, no missed channel, and, when some run held a movable stored oracle channel, at least one run
    where one moved. A missing or malformed record gives (False, None). extract.py stops on a failure at extraction;
    metadata_check reads the stored record again on a real cache."""
    try:
        per = rec["channels"]
        missed = [c for c in per if int(per[c]["movable_runs"]) > 0 and int(per[c]["moved_runs"]) == 0]
        ok = not missed and not (int(rec["movable_runs"]) > 0 and int(rec["moved_runs"]) == 0)
    except (KeyError, TypeError, ValueError, AttributeError):
        return False, None
    return ok, missed


# ------------------------------------------------------------------------------------------ layout
def validate(arrays):
    """Raise CacheError if `arrays` breaks the v1 layout: the eight run arrays with their dtypes and length n; arm
    and event_source from their fixed sets; event -2, -1 or a step inside [0, T); every channel a float64 (n, T_max)
    array with T_max = max(T), named with a known prefix, and NaN at every column >= the run's T."""
    for k in META_KEYS:
        if k not in arrays:
            raise CacheError("missing array %r" % k)
    n = len(arrays["run_id"])
    for k in META_KEYS:
        a = np.asarray(arrays[k])
        if a.ndim != 1 or len(a) != n:
            raise CacheError("%s must be 1-D of length %d" % (k, n))
        if k in STR_KEYS and a.dtype.kind != "U":
            raise CacheError("%s must be a str array, not %s" % (k, a.dtype))
        if k in INT_KEYS and a.dtype != np.int64:
            raise CacheError("%s must be int64, not %s" % (k, a.dtype))
    if len(set(arrays["run_id"].tolist())) != n:
        raise CacheError("run_id values repeat")
    bad = sorted(set(arrays["arm"].tolist()) - set(ARMS))
    if bad:
        raise CacheError("arm values outside %s: %s" % (ARMS, bad))
    bad = sorted(set(arrays["event_source"].tolist()) - set(EVENT_SOURCES))
    if bad:
        raise CacheError("event_source values outside %s: %s" % (EVENT_SOURCES, bad))
    T = arrays["T"]
    if n and int(T.min()) < 0:
        raise CacheError("negative T")
    tmax = int(T.max()) if n else 0
    for e, t in zip(arrays["event"].tolist(), T.tolist()):
        if not (e in (NO_EVENT, NO_ORACLE) or 0 <= e < t):
            raise CacheError("event %d outside [0, T=%d) and not -1 or -2" % (e, t))
    for k, a in arrays.items():
        if k in META_KEYS:
            continue
        if not k.startswith(CH) or not k[len(CH):].startswith(PREFIXES):
            raise CacheError("unexpected key %r" % k)
        if a.dtype != np.float64 or a.shape != (n, tmax):
            raise CacheError("%s must be float64 of shape (%d, %d), not %s %s" % (k, n, tmax, a.dtype, a.shape))
        for i, t in enumerate(T.tolist()):
            if not np.isnan(a[i, t:]).all():
                raise CacheError("%s run %d has values past its T=%d" % (k, i, t))
    return True


# ------------------------------------------------------------------------------------------ writing
def family_arrays(records, channel_order):
    """Records (dicts with the eight run fields and "channels": {name: 1-D array of length <= T}) to the family's
    arrays: str arrays, int64 arrays, and "c:<name>" float64 (n, T_max), NaN-padded past each run's T and NaN where
    a run lacks the channel. channel_order: every channel name, in the order to list them."""
    n = len(records)
    tmax = max([int(r["T"]) for r in records] or [0])
    out = {}
    for k in STR_KEYS:
        out[k] = np.array([str(r[k]) for r in records], dtype=str) if n else np.array([], dtype="<U1")
    for k in INT_KEYS:
        out[k] = np.array([int(r[k]) for r in records], dtype=np.int64)
    for name in channel_order:
        m = np.full((n, tmax), np.nan)
        for i, r in enumerate(records):
            x = r["channels"].get(name)
            if x is None:
                continue
            x = np.asarray(x, float)
            if x.ndim != 1 or len(x) > int(r["T"]):
                raise CacheError("%s of %s has shape %s, T=%d" % (name, r["run_id"], x.shape, int(r["T"])))
            m[i, :len(x)] = x
        out[CH + name] = m
    return out


def write_npz(path, arrays):
    """An .npz np.load reads (one .npy member per key), with a fixed member time and sorted keys, so the same arrays
    give the same bytes. Never pickles."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".part")
    with zipfile.ZipFile(tmp, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for k in sorted(arrays):
            zi = zipfile.ZipInfo(k + ".npy", date_time=ZIP_TIME)
            zi.compress_type = zipfile.ZIP_DEFLATED
            zi.external_attr = 0o644 << 16
            with zf.open(zi, "w", force_zip64=True) as f:
                np.lib.format.write_array(f, np.asanyarray(arrays[k]), allow_pickle=False)
    tmp.replace(path)
    return sha256_bytes(path.read_bytes())


def _clean(o):
    if isinstance(o, dict):
        return {str(k): _clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_clean(v) for v in o]
    if isinstance(o, np.generic):
        return _clean(o.item())
    if isinstance(o, float) and not math.isfinite(o):
        return None
    return o


def write_text(path, text):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8", newline="\n")


def source_lines(idx):
    """{source path: LF SHA-256} from an index: each run's source_path and extra_sources, and each family's inputs."""
    out = {}
    for fam in idx.get("families", {}).values():
        for r in fam.get("runs", []):
            if r.get("source_path") and r.get("source_sha256_lf"):
                out[r["source_path"]] = r["source_sha256_lf"]
            for x in r.get("extra_sources", []):
                out[x["path"]] = x["sha256_lf"]
        for x in fam.get("inputs", []):
            out[x["path"]] = x["sha256_lf"]
    return out


def write_index_and_manifest(out_dir, idx):
    """Write out/index.json (LF, indent 1), then out/MANIFEST.sha256: one line per family npz (raw SHA-256) and for
    index.json (LF SHA-256), relative to out/, then one "source:" line per source file (LF SHA-256, relative to the
    source root)."""
    out_dir = Path(out_dir)
    idx = dict(idx)
    idx["created_utc"] = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    text = json.dumps(_clean(idx), indent=1, allow_nan=False) + "\n"
    write_text(out_dir / INDEX, text)
    lines = ["# %s MANIFEST. Lines: <SHA-256>  <path>. Cache files are relative to this folder (npz: raw bytes; "
             "index.json: CRLF read as LF). Lines starting \"%s\" are source files, relative to the source root, "
             "CRLF read as LF." % (CONTRACT, SOURCE)]
    for fam in sorted(idx.get("families", {})):
        p = out_dir / (fam + ".npz")
        lines.append("%s  %s" % (sha256_bytes(p.read_bytes()), p.name))
    lines.append("%s  %s" % (sha256_lf((out_dir / INDEX).read_bytes()), INDEX))
    for path, h in sorted(source_lines(idx).items()):
        lines.append("%s  %s%s" % (h, SOURCE, path))
    write_text(out_dir / MANIFEST, "\n".join(lines) + "\n")
    return idx
