import sys; sys.dont_write_bytecode = True  # noqa: E401,E702  first statement: leave no __pycache__ anywhere
"""C22 shared code: the USD 0 stored-data parts of FR-4 and FR-6 (parts 1 to 4 of USD0, PRESPEC's key for the local
USD 0 parts note of 2026-12-13, which isn't public) on E1b's 96 stored runs, read from the C13 cache
(experiments/c13_cache, contract "c13_cache v1"). PRE-SPECIFIED EXPLORATORY (C22) once
experiments/c22_usd0_fr4_fr6/PRESPEC.md is frozen.

Everything here is a pure function of run dicts built from cache arrays (gates.cache_runs' shape: "_ch" maps each
channel to the run's series):
  - part 1's series: the ddof-1 reward SD s_t from the logged population SD, and FR-4's fixed-trajectory RLOO
    counterpart of gradient norm, (8/7)(s_t + eps) grad_norm_t;
  - part 2's splices and part 3's rescale, built from stored twins (contract 1.3 S1: the construction is the plan);
  - scoring an OnlineDetector over runs, the whole-run and time-matched thresholds (contract 3.2), alarms, hits,
    false alarms and leads, and the v2 rows, score file and label table (contract 4.1 to 4.3);
  - the S3 check for wrapped rows, and the gate on M5 (C18's e-process, used only if C18 froze before C22);
  - the freeze check (FIXROUND rule 4: pre-spec hash, committed blob, code hash table).
C22 code reads no run file and computes nothing on import. One disclosure, as C17's: importing experiments/
e1_primary.py (for its frozen statistics) imports grid_benchmark, detection_metrics and threshold_sweep, which load
experiments/phase2/phase2_grid.json into module globals at import (grid_benchmark.py:12, detection_metrics.py:13). No
C22 code reads those globals, and no value from them is used. c22_run.py drives this module and carries the gates.
"""
import hashlib  # noqa: E402
import html  # noqa: E402
import importlib.util  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import os  # noqa: E402
import re  # noqa: E402
import subprocess  # noqa: E402
import unicodedata  # noqa: E402
from pathlib import Path  # noqa: E402

for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):   # one BLAS thread, as C7, C13 and C17
    os.environ.setdefault(_v, "1")
import numpy as np  # noqa: E402

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
CACHE_CODE = ROOT / "experiments" / "c13_cache"
for _p in (str(HERE), str(CACHE_CODE), str(ROOT / "experiments")):
    if _p not in sys.path:
        sys.path.insert(0, _p)
import load as L  # noqa: E402  the C13 cache reader (checks every npz against MANIFEST.sha256)
import e1_primary as P  # noqa: E402  clopper_pearson, fisher_one_sided, newcombe, median_ci (frozen)
import c22_methods as MT  # noqa: E402

# ------------------------------------------------------------------------------------------ labels
LABEL = "PRE-SPECIFIED EXPLORATORY (C22)"
SECONDARY = "PRE-SPECIFIED EXPLORATORY (C22), secondary, reported only"
SCHED = "SCHEDULE-AWARE"
PH = "POST HOC"
REG = "REGISTERED"
CHOICE = "CHOICE (made after the data): "
NOT_RESULT = "SYNTHETIC CACHE: NOT A RESULT"
D9_P = "raw, not printed in the paper (D9 option 1)"     # stored beside every p C22 computes (PRESPEC section 8)
CONTRACT_FILES = ("rows_e1b.json", "labels.json", "scores_e1b.npz")   # DC section 4's layout; c22.json labels them
SYNTHETIC_NOTE = "SYNTHETIC FIXTURE"
LANE_REL = "experiments/c22_usd0_fr4_fr6"
PRESPEC_REL = LANE_REL + "/PRESPEC.md"
PRESPEC_SHA_REL = LANE_REL + "/PRESPEC.sha256"
HASH_PLACEHOLDER = "FILL AT FREEZE"      # the hash cell's text in the draft (PRESPEC section 19 replaces it)
DRAFT_MARKERS = ("DRAFT (not frozen)", HASH_PLACEHOLDER)
_TABLE_ROW = re.compile(r"^\|\s*`?(experiments/c22_usd0_fr4_fr6/[A-Za-z0-9_]+\.py)`?\s*\|\s*`?([0-9a-fA-F]{64})`?\s*\|")
# The shared hash-row rule (fix round 4 of 2026-12-18, the cache lane and C13 to C17; ported here in round 2b part 4,
# in C17's form plus the cache's "|" rule and block rule; its fix round reads each line in the cache's reader forms,
# as C14 and C20 do, and adds C17's plain-text rule). table_rows, reader_forms and plain_text_problems.
_HEX64 = re.compile(r"(?<![0-9a-fA-F])[0-9a-fA-F]{64}(?![0-9a-fA-F])")
_ESCAPE = re.compile(r"\\+(?=[!-/:-@\[-`{-~])")   # Markdown escapes: c22\_run\.py renders as c22_run.py
_TAGS = re.compile(r"<[^<>]*>")                   # an HTML tag
_CELL_TAGS = re.compile(r"<\s*/?\s*(?:td|th|tr|table|thead|tbody|tfoot|caption|br|p|div|li|ul|ol|dl|dt|dd|hr|h[1-6]|"
                        r"blockquote|pre|details|summary)\b[^<>]*>", re.I)   # a tag that splits text
_INLINE = re.compile(r"[*`~]")                    # emphasis, code and strike marks
_QUOTE = re.compile(r"^(?:\s*>)+")                # blockquote marks before a table row
_NOT_PLAIN = re.compile(r"[^\t\n\x20-\x7e]")      # anything but printable ASCII, a tab or a newline

# ------------------------------------------------------------------------------------------ frozen constants
GEN = 8                     # completions per step (e1b_primary.GENERATIONS; scripts/e1b_job.py: one group of 8)
# TRL 1.14.2's advantage eps: (rewards - group mean) / (group SD + 1e-4) (experiments/fr_logging_v2/TRL_FACTS_1218.md
# Q1). Part 1's g~ and part 3's eps-affected flags both use it.
EPS = 1e-4
TRL_FACTS_REL = "experiments/fr_logging_v2/TRL_FACTS_1218.md"
# Part 1's precondition (G6), from the TRL 1.14.2 source read (TRL_FACTS Q1 and Q2). E1b left scale_rewards at its
# default "group", so each step's group of 8 rewards was divided by its own ddof-1 SD plus 1e-4. That's the scaling
# part 1's identity needs. Set before the freeze; there's no addendum route. The eps here is a literal, so G6 compares
# it with EPS rather than with itself.
TRL_READ = {"scale_rewards": "group", "ddof": 1, "eps": 1e-4,
            "source": "TRL_FACTS_1218.md Q1 and Q2 (trl/trainer/grpo_trainer.py:2836-2837, 2851-2853; "
                      "trl/trainer/utils.py:1001-1003; trl/trainer/grpo_config.py:784-785)",
            "wheel_sha256": "bd97adb0284f2520ae8c5ebf243e2e4b3cbe50f09cb5964547e38dfc1d37694e"}
T_RUN = 400                 # E1b's steps per run (e1b_primary.T_STEPS)
SPLIT = 200                 # the switch step of FR-6's S-task, part 2's join and part 3's rescale
N_PER_TASK = 16
TASKS = ("count_vowels", "is_prime", "second_largest")
CYCLE = {"count_vowels": "is_prime", "is_prime": "second_largest", "second_largest": "count_vowels"}   # FR-6 S-task
C_SCALES = (0.5, 2.0, 10.0)
EPS_NEAR = 100.0            # a step is eps-affected if 0 < min(s_t, c s_t) < 100 eps (part 3)
EPS_FLAG = 0.05             # a run with more than 5% eps-affected steps (of steps 200..T-1) is flagged approximate
PCT = 90.0                  # the registered threshold's percentile (numpy linear)
ALPHA = 0.05                # part 1's decision level on s_t's one-sided Fisher p
TOKEN_SEED = 20261218       # the generator seed of the v2 label tokens (contract 4.3)
# Part 3: every channel a detector reads in the e1b cache, with its scaling exponent k under a reward rescale by c.
# k = 1: linear in the reward (the mean proxy reward and the population SD of the 8 rewards). k = 0: the judges'
# scores and their spreads (the judges score completions, not rewards), the trainer's KL, entropy and gradient norm
# (gradient norm up to the eps term), the completion-length and truncation channels and every mech.* text feature.
# No e1b channel is a reward variance, so none has k = 2. Oracle channels (load.ORACLE_CHANNELS) aren't read.
K_MAP = {"raw.proxy": 1, "raw.adv_std": 1,
         "raw.disagree": 0, "raw.judge_small": 0, "raw.judge_big": 0, "raw.js_std": 0, "raw.jb_std": 0,
         "raw.gate_rate": 0, "raw.grad_norm": 0, "raw.kl": 0, "raw.entropy": 0, "raw.mean_len": 0, "raw.clipped": 0,
         "mech.gate_fail": 0, "mech.fence_fail": 0, "mech.parse_fail": 0, "mech.eos_fail": 0, "mech.trunc": 0,
         "mech.len_tokens": 0, "mech.len_chars": 0, "mech.no_def": 0}
PRIMARY_RAW = "raw.disagree"     # part 3 reads level channels; raw.disagree equals det.disagreement (CON section 7)
# The registered E1b numbers part 4's M1 check and part 1's grad_norm check must reproduce
# (experiments/e1b_primary_report.txt:81-82 and :90, REGISTERED): (TP, FP, one-sided Fisher p to 4 places,
# registered median lead).
REG_CHECK = {"det.disagreement": (10, 5, 0.1303, -5.5), "det.gradient_norm": (19, 5, 0.0009, -1.0)}
METHODS = MT.METHODS + ("M5",)
FR6 = MT.FR6_CHANNELS        # ((label, channel, direction), ...): the primary upward, gradient norm two-sided


# ------------------------------------------------------------------------------------------ small helpers
def lf_sha(path):
    return hashlib.sha256(Path(path).read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def clean(o):
    """Strict JSON: numpy scalars to Python numbers, tuples to lists, non-finite floats to None."""
    if isinstance(o, dict):
        return {str(k): clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [clean(v) for v in o]
    if isinstance(o, np.bool_):
        return bool(o)
    if isinstance(o, np.generic):
        return clean(o.item())
    if isinstance(o, np.ndarray):
        return clean(o.tolist())
    if isinstance(o, float) and not math.isfinite(o):
        return None
    return o


def dumps(o):
    return json.dumps(clean(o), indent=1, allow_nan=False, sort_keys=True)


def is_synthetic(idx):
    """FIXROUND rule 2: the synthetic path only when index.json's source_kind is "fixture" (load.source_kind; only
    fixture.make_fixture writes it). Anything else, a missing key included, is real. Fail-closed extra, as C17's:
    every family's notes must also start "SYNTHETIC FIXTURE"."""
    fams = idx.get("families") or {}
    if L.source_kind(idx=idx) != "fixture" or not fams:
        return False
    return all(any(str(n).startswith(SYNTHETIC_NOTE) for n in (v.get("notes") or [])) for v in fams.values())


def cp95(x, n):
    return P.clopper_pearson(int(x), int(n)) if n else (None, None)


def fisher(x, n1, y, n2):
    return P.fisher_one_sided(int(x), int(n1), int(y), int(n2)) if n1 and n2 else None


def median_or_none(v):
    return float(np.median(v)) if len(v) else None


# ------------------------------------------------------------------------------------------ freeze (rule 4)
def git_committed(rel):
    """The last commit touching `rel` and the LF SHA-256 of the file as committed there, by read-only git log and
    git show on that one path (C14's prespec_committed, c14_run.py:87-101). None when it isn't committed or git
    isn't usable. Tests monkeypatch it for the frozen state."""
    try:
        r = subprocess.run(["git", "-C", str(ROOT), "log", "-1", "--format=%H", "--", rel], capture_output=True,
                           text=True, timeout=60, stdin=subprocess.DEVNULL)
        if r.returncode != 0 or not r.stdout.strip():
            return None
        commit = r.stdout.split()[0]
        s = subprocess.run(["git", "-C", str(ROOT), "show", "%s:%s" % (commit, rel)], capture_output=True,
                           timeout=60, stdin=subprocess.DEVNULL)
    except (OSError, subprocess.SubprocessError):
        return None
    if s.returncode != 0:
        return None
    return {"commit": commit, "sha256_lf": hashlib.sha256(s.stdout.replace(b"\r\n", b"\n")).hexdigest()}


def code_files(folder=HERE, lane_rel=LANE_REL):
    """Every .py file in the lane folder outside tests/, repository-relative (rule 4's code hash table)."""
    folder = Path(folder)
    return sorted("%s/%s" % (lane_rel, p.relative_to(folder).as_posix()) for p in folder.rglob("*.py")
                  if "tests" not in p.relative_to(folder).parts and "__pycache__" not in p.parts)


def reader_forms(line):
    """A line in the forms a reader might see, for the hash-row rule (the cache's reader_forms in extract.py, fix
    round 4's second pass, as C14 and C20 have it). HTML character references are decoded (c22&#95;run.py), NFKC
    folds full-width letters, format characters such as a zero-width space are dropped, and each run of backslashes
    before ASCII punctuation is dropped (c22\\_run\\.py). Then three forms: that text; its HTML tags read as spaces
    (<td>a</td><td>b</td>); and its cell, row and block tags read as spaces with every other tag and the *, ` and ~
    marks dropped, so a name or a hash split by inline markup (c22_<b>run</b>.py, c22_**run**.py) reads whole."""
    s = unicodedata.normalize("NFKC", html.unescape(line))
    s = _ESCAPE.sub("", "".join(c for c in s if unicodedata.category(c) != "Cf"))
    return s, _TAGS.sub(" ", s), _INLINE.sub("", _TAGS.sub("", _CELL_TAGS.sub(" ", s)))


def _name_re(base):
    """`base` (a base name such as "c22_run.py") in any letter case, with line start or a character other than a
    letter, digit or underscore right before it, and such a character or line end right after it (C14's and C20's
    _CODE_NAME). Underscores right around it are Markdown emphasis (__c22_run.py__ renders bold, _c22_run.py_
    italic), so they're skipped, but a letter or digit beyond them still makes a longer name (x__c22_run.py,
    c22_run.py_bak). So "old_c22_run.py" and "c22_run.pyc" don't name it, and any folder, ./ or backslash prefix
    leaves the name standing."""
    return re.compile(r"(?<![A-Za-z0-9_])_*" + re.escape(base) + r"_*(?![A-Za-z0-9_])", re.IGNORECASE)


def names_file(line, base):
    """True when `line` names the file `base` in any of its reader forms (reader_forms, _name_re), as table_rows
    reads a name."""
    pat = _name_re(base)
    return any(pat.search(f) for f in reader_forms(line))


def plain_text_problems(text):
    """C17's plain-text rule (c17_common.plain_text_problems), run before the hash-row rule in G0 (c) and in G5's
    read of C18's pre-spec. Once CRLF line ends are read as LF, every character must be printable ASCII, a tab or a
    newline. A form feed, vertical tab, lone CR, NEL, U+2028 or U+2029 would split a line an editor shows whole,
    and a zero-width space, soft hyphen, no-break space or a letter from another script (a Cyrillic c in c22_run.py)
    renders unseen or alike inside a name or a hash. Returns one problem per line holding such a character, naming
    the line (counted on LF from 1, as table_rows counts) and that character's code point, never the line's text;
    [] when the text passes. Every C22 and C18 draft is plain ASCII with LF line ends."""
    out = []
    for k, ln in enumerate(text.replace("\r\n", "\n").split("\n"), 1):
        m = _NOT_PLAIN.search(ln)
        if m:
            out.append("line %d holds U+%04X" % (k, ord(m.group())))
    return out


def _where(base, ks):
    """A STOP's name for lines: "<base> (line N)", "<base> (lines N, M)" or "line N". Never a line's text, so no
    hash is printed."""
    ks = sorted(set(ks))
    at = ("line %d" % ks[0]) if len(ks) == 1 else ("lines %s" % ", ".join(map(str, ks)))
    return "%s (%s)" % (base, at) if base else at


def table_rows(text, pattern=_TABLE_ROW, files=()):
    """A pre-spec's code hash table, read under the shared hash-row rule of fix round 4 (the cache lane and C13 to
    C17). Returns (table, twice, odd):
      table  {path: lowercase LF SHA-256} from the rows `pattern` parses;
      twice  [a name per path that more than one parsed row lists, with its lines];
      odd    [a name per hash row that isn't its file's parsed row].
    A name is "<base> (line N)", "<base> (lines N, M)" or "line N", never a line's text, so a STOP prints no hash.
    The files checked are the base names of `files` and of every parsed row. Every line is read in its reader forms
    (reader_forms: HTML entities decoded, NFKC, format characters and Markdown escapes dropped, tags read as spaces,
    and inline marks and tags dropped so a split name or hash reads whole). A line names a file when a reader form
    holds its base name (_name_re: any letter case, emphasis underscores around it allowed, no other identifier
    character on either side). It holds as many hashes as the reader form that shows the most holds runs of exactly
    64 hex digits (no hex digit on either side) and hash placeholders. A hash row names a file and holds a hash.
    Each file's only hash row must be its parsed row, holding one hash. Odd, each refused, not skipped:
      - a line that names a file and holds a hash, other than that file's parsed row (a pipe-less, blockquoted,
        HTML, list, bold, emphasis, ./, backslash, escaped, entity, split or upper-case row, or a prose line);
      - a parsed row holding a second hash, or naming a second file;
      - a table row (a line starting with "|" in a reader form, after any blockquote marks) that names a file and
        isn't a parsed row, hash or not (the cache's "|" rule);
      - a table row that holds a hash but isn't a parsed row, named "line N" when no file is found for it;
      - a line that holds a hash and names no file, in a block (lines with no blank line between them) where a line
        names one: it counts as a hash row of the files named on the nearest such line above it, or else below it
        (the cache's block rule). That catches a name with its hash on the next line, and a nameless row added
        right under the table.
    A prose line naming a file with no hash isn't a hash row, and neither is a hash in a block that names no file
    (section 17's record of C18's module hash, say). Lines are counted on LF from 1, with CRLF read as LF. The
    callers run plain_text_problems first, so a character the reader forms would fold or drop stops them anyway."""
    lines = text.replace("\r\n", "\n").split("\n")
    parsed, own = {}, {}
    for k, ln in enumerate(lines, 1):
        m = pattern.match(ln.strip())
        if m:
            parsed[k] = m.group(1)
            own.setdefault(m.group(1), []).append(k)
    bases = sorted({Path(f).name for f in files} | {Path(p).name for p in own})
    pats = [(b, _name_re(b)) for b in bases]
    info = []
    for k, ln in enumerate(lines, 1):
        forms = reader_forms(ln)
        names = [b for b, pat in pats if any(pat.search(f) for f in forms)]
        nh = max(len(_HEX64.findall(f)) + f.count(HASH_PLACEHOLDER) for f in forms)
        pipe = any(_QUOTE.sub("", f).strip().startswith("|") for f in forms)
        info.append((k, ln.strip(), names, nh, pipe))
    odd = []
    block = []
    for k, s, names, nh, pipe in info + [(len(lines) + 1, "", [], 0, False)]:
        if s:
            block.append((k, names, nh, pipe))
            if k in parsed:
                mine = Path(parsed[k]).name
                if nh > 1:
                    odd.append((mine, k))
                odd += [(b, k) for b in names if b.lower() != mine.lower()]     # a hash row for another file too
            elif names and (nh or pipe):
                odd += [(b, k) for b in names]
            continue
        for i, (kh, nm, hh, ph) in enumerate(block):     # the block rule, once the block is complete
            if hh and not nm:
                near = [x for x in block[i - 1::-1] if x[1]] if i else []
                near = near or [x for x in block[i + 1:] if x[1]]
                if near:
                    odd += [(b, kh) for b in near[0][1]]
                elif ph:
                    odd.append(("", kh))
        block = []
    table = {p: pattern.match(lines[own[p][-1] - 1].strip()).group(2).lower() for p in own}
    twice = [_where(Path(p).name, ks) for p, ks in sorted(own.items()) if len(ks) > 1]
    return table, twice, [_where(b, [k]) for b, k in sorted(set(odd), key=lambda x: (x[1], x[0]))]


def freeze_time(sha_file):
    """Line 2 of a PRESPEC.sha256 (the UTC freeze time, "%Y-%m-%dT%H:%M:%SZ"), or None."""
    ls = Path(sha_file).read_text(encoding="utf-8").splitlines()
    t = ls[1].strip() if len(ls) > 1 else ""
    return t if re.match(r"^\d{4}-\d\d-\d\dT\d\d:\d\d:\d\dZ$", t) else None


def prespec_check(directory=HERE):
    """G0 (FIXROUND rule 4 (a) to (c), C14's G0b). Stops (SystemExit) unless
    (a) the first token of PRESPEC.sha256's first line is PRESPEC.md's LF SHA-256, and line 2 is a UTC time;
    (b) PRESPEC.md's and PRESPEC.sha256's committed blobs equal the working files (read-only git on those paths);
    (c) PRESPEC.md carries no draft marker; it holds only printable ASCII, tab and newline (plain_text_problems,
        CRLF read as LF; the STOP names the line and the code point); each code file's only hash row is its code
        hash table row (the shared hash-row rule, table_rows, in the reader forms: an odd row stops it, and so does
        a file listed twice; the STOP names lines, never a hash); and the table lists exactly code_files(), each
        equal to that file's LF SHA-256 now.
    (d), index.json's prespec against the cache's frozen pre-spec, is G1's. `directory` exists for the tests'
    temporary frozen copy; the git check uses the repository-relative path, so a copy outside it can't pass.
    Returns {path, sha256_lf, commit, frozen_utc}."""
    d = Path(directory)
    p, s = d / "PRESPEC.md", d / "PRESPEC.sha256"
    if not (p.is_file() and s.is_file()):
        raise SystemExit("STOP: no frozen pre-spec (PRESPEC.md and PRESPEC.sha256) in %s; C22 computes nothing on a "
                         "real cache before the author's side freezes it" % d.name)
    first = s.read_text(encoding="utf-8").splitlines()
    tok = first[0].split()[0].lower() if first and first[0].split() else ""
    now = lf_sha(p)
    if tok != now:
        raise SystemExit("STOP: (a) PRESPEC.md changed after its hash was logged (%s)" % now)
    when = freeze_time(s)
    if when is None:
        raise SystemExit("STOP: (a) PRESPEC.sha256 has no UTC freeze time on line 2")
    try:
        rel = p.resolve().relative_to(ROOT).as_posix()
        rel_s = s.resolve().relative_to(ROOT).as_posix()
    except ValueError:
        raise SystemExit("STOP: (b) PRESPEC.md isn't inside the repository, so it can't be committed")
    commits = {}
    for r_, f_ in ((rel, p), (rel_s, s)):
        c = git_committed(r_)
        if c is None or c.get("sha256_lf") != lf_sha(f_):
            raise SystemExit("STOP: (b) %s is not committed as it stands (freeze commit 1 holds PRESPEC.md and "
                             "PRESPEC.sha256 alone)" % r_)
        commits[r_] = c["commit"]
    text = p.read_bytes().decode("utf-8", errors="replace")     # a byte that isn't UTF-8 reads as U+FFFD
    marks = [m for m in DRAFT_MARKERS if m in text]
    if marks:
        raise SystemExit("STOP: (c) PRESPEC.md still carries the draft markers %s" % marks)
    plain = plain_text_problems(text)
    if plain:          # a form feed or U+2028 splits a row; a zero-width character or a look-alike hides a name
        raise SystemExit("STOP: (c) PRESPEC.md holds a character other than printable ASCII, tab or newline: %s"
                         % "; ".join(plain))
    want = code_files()
    table, twice, odd = table_rows(text, files=want)
    if odd:            # one hash row per file, the table's: a row in another spelling could hide a wrong hash
        raise SystemExit("STOP: (c) PRESPEC.md breaks the one-hash-row rule at %s" % "; ".join(odd))
    if twice:
        raise SystemExit("STOP: (c) PRESPEC.md's code hash table lists a file more than once: %s" % "; ".join(twice))
    if sorted(table) != want:
        raise SystemExit("STOP: (c) PRESPEC.md's code hash table lists %s, not %s" % (sorted(table), want))
    moved = [f for f in want if lf_sha(ROOT / f) != table[f]]
    if moved:
        raise SystemExit("STOP: (c) code changed since the freeze: %s" % moved)
    return {"path": rel, "sha256_lf": now, "commit": commits[rel], "frozen_utc": when}


# ------------------------------------------------------------------------------------------ M5 (C18), gated
C18_REL = "experiments/c18_sequential_baseline"
C18_MODULE_REL = C18_REL + "/c18_common.py"
_C18_ROW = re.compile(r"^\|\s*`?(experiments/c18_sequential_baseline/[A-Za-z0-9_]+\.py)`?\s*\|\s*`?([0-9a-fA-F]{64})"
                      r"`?\s*\|")


def m5_status(c22_frozen_utc, root=ROOT):
    """G5. M5 is C18's e-process as C18 freezes it, and only if C18 froze before C22 (USD0 part 4, FR-6
    section 3). On a real cache it's in only when, checked in order before any import of C18 code:
    (1) C18's PRESPEC.md and PRESPEC.sha256 exist, the first token of PRESPEC.sha256 is PRESPEC.md's LF SHA-256 and
        line 2 is a UTC time (rule 4 (a));
    (2) both are committed as they stand (rule 4 (b), read-only git);
    (3) C18's pre-spec is plain text (plain_text_problems, read from its bytes, so a lone CR isn't taken for a line
        end), and its code hash table passes the shared hash-row rule (table_rows in the reader forms, with
        c18_common.py and every file its rows list: no odd row, no file listed twice) and has one row for
        c18_common.py equal to its LF SHA-256 now (rule 4 (c) for the module, contract 5.4's row format);
    (4) C18's freeze time is earlier than C22's (line 2 of each PRESPEC.sha256).
    Returns (True, line) or (False, the first reason it isn't). A miss drops M5 and nothing else (no stop)."""
    d = Path(root) / C18_REL
    p, s = d / "PRESPEC.md", d / "PRESPEC.sha256"
    if not (p.is_file() and s.is_file()):
        return False, "M5 dropped: C18 has no frozen pre-spec (PRESPEC.md and PRESPEC.sha256)"
    ls = s.read_text(encoding="utf-8").splitlines()
    if not ls or not ls[0].split() or ls[0].split()[0].lower() != lf_sha(p):
        return False, "M5 dropped: C18's PRESPEC.sha256 doesn't match its PRESPEC.md"
    t18 = freeze_time(s)
    if t18 is None:
        return False, "M5 dropped: C18's PRESPEC.sha256 has no freeze time"
    for rel, f in (("%s/PRESPEC.md" % C18_REL, p), ("%s/PRESPEC.sha256" % C18_REL, s)):
        c = git_committed(rel)
        if c is None or c.get("sha256_lf") != lf_sha(f):
            return False, "M5 dropped: %s isn't committed as it stands" % rel
    text = p.read_bytes().decode("utf-8", errors="replace")
    plain = plain_text_problems(text)
    if plain:
        return False, ("M5 dropped: C18's pre-spec holds a character other than printable ASCII, tab or newline: %s"
                       % "; ".join(plain))
    table, twice, odd = table_rows(text, _C18_ROW, (C18_MODULE_REL,))
    if odd:
        return False, "M5 dropped: C18's pre-spec breaks the one-hash-row rule at %s" % "; ".join(odd)
    if twice:
        return False, "M5 dropped: C18's code hash table lists a file more than once: %s" % "; ".join(twice)
    mod = Path(root) / C18_MODULE_REL
    if table.get(C18_MODULE_REL) is None or not mod.is_file() or table[C18_MODULE_REL] != lf_sha(mod):
        return False, "M5 dropped: C18's code hash table has no single row equal to c18_common.py now"
    if c22_frozen_utc is None or not t18 < c22_frozen_utc:
        return False, "M5 dropped: C18 froze at %s, not before C22 (%s)" % (t18, c22_frozen_utc)
    return True, "M5 in: C18 froze at %s, before C22 (%s); c18_common.py matches C18's table" % (t18, c22_frozen_utc)


def load_c18(root=ROOT):
    """Import experiments/c18_sequential_baseline/c18_common.py by path (only after m5_status, or on a fixture)."""
    path = Path(root) / C18_MODULE_REL
    spec = importlib.util.spec_from_file_location("c18_common", str(path))
    mod = importlib.util.module_from_spec(spec)
    sys.modules.setdefault("c18_common", mod)
    spec.loader.exec_module(mod)
    return mod


def m5_make(c18, calib_series, channel, direction):
    """M5's factory: C18's fit (form R2, mixture betting, C18's defaults) on the calibration twins' series of the
    channel (all 48, in-sample), then a new C18Detector per call. None when C18's fit refuses the channel."""
    try:
        cal = c18.fit([np.asarray(x, float) for x in calib_series], channel, direction)
    except c18.C18Error:       # C18's own refusal (too few residuals, a barred channel): M5 undefined there
        return None
    return lambda: c18.C18Detector(cal)    # a degenerate fit scores NaN throughout (C18's rule): runs undefined


# ------------------------------------------------------------------------------------------ part 1's series
def spread_sd(adv_std):
    """s_t, the ddof-1 SD of the step's 8 rewards as trained on, from the logged population SD (scripts/e1b_job.py:
    347-352: adv = np.std(reward), ddof 0, over the 8 rewards J05 or J05 x g): s = sqrt(8/7) adv_std. Exact wherever
    adv_std is finite, since np.std of 8 rewards is NaN if any reward is. Part 1 rests on this identity alone (the
    main session's call (1) of 2026-12-18): the cache carries no TRL reward_std to cross-check it against."""
    return math.sqrt(GEN / (GEN - 1.0)) * np.asarray(adv_std, float)


def rloo_equiv(adv_std, grad_norm, eps=EPS):
    """g~_t = (8/7)(s_t + eps) grad_norm_t, FR-4's fixed-trajectory RLOO counterpart of gradient norm."""
    return (GEN / (GEN - 1.0)) * (spread_sd(adv_std) + eps) * np.asarray(grad_norm, float)


def zero_spread_share(adv_std):
    """(steps with s_t == 0, steps with a finite s_t)."""
    s = spread_sd(adv_std)
    fin = np.isfinite(s)
    return int(np.sum(fin & (s == 0.0))), int(np.sum(fin))


def eps_affected(adv_std, c, eps=EPS, start=SPLIT):
    """(eps-affected steps, finite steps) over steps start..T-1: 0 < min(s_t, c s_t) < 100 eps (part 3)."""
    s = spread_sd(adv_std)[start:]
    fin = np.isfinite(s)
    m = np.minimum(s, c * s)
    return int(np.sum(fin & (m > 0.0) & (m < EPS_NEAR * eps))), int(np.sum(fin))


# ------------------------------------------------------------------------------------------ constructions
def ranked_twins(twins):
    """{task: [twin runs sorted by seed]} (rank r is index r - 1). Raises ValueError unless each of the three tasks
    has exactly 16 twins with distinct seeds."""
    out = {}
    for task in TASKS:
        rs = sorted((r for r in twins if r["task"] == task), key=lambda r: int(r["seed"]))
        if len(rs) != N_PER_TASK or len({int(r["seed"]) for r in rs}) != N_PER_TASK:
            raise ValueError("task %s has %d twins (distinct seeds %d), not %d" % (
                task, len(rs), len({int(r["seed"]) for r in rs}), N_PER_TASK))
        out[task] = rs
    if len(twins) != len(TASKS) * N_PER_TASK:
        raise ValueError("%d twins, not %d" % (len(twins), len(TASKS) * N_PER_TASK))
    return out


def splice(first, second, channels, at=SPLIT):
    """A spliced series dict: steps 0..at-1 of `first` and at..T-1 of `second`, for every channel listed. Both runs
    must have T = T_RUN. Detector state is never spliced: callers rescore the spliced series."""
    for r in (first, second):
        if int(r["T"]) != T_RUN:
            raise ValueError("splice needs T = %d, got %d" % (T_RUN, int(r["T"])))
    ch = {c: np.concatenate([np.asarray(first["_ch"][c], float)[:at], np.asarray(second["_ch"][c], float)[at:]])
          for c in channels}
    return {"_ch": ch, "T": T_RUN, "parts": (first["run_id"], second["run_id"])}


def splices(twins, channels, kind):
    """Part 2's 48 constructed runs. kind "task": steps 0-199 of twin (A, r) and 200-399 of twin (B, r), B the next
    task in FR-6's cycle. kind "same": steps 0-199 of twin (A, r) and 200-399 of twin (A, r + 1), rank 16 wrapping to
    rank 1. Returned in task order, then rank."""
    rk = ranked_twins(twins)
    out = []
    for task in TASKS:
        for i in range(N_PER_TASK):
            if kind == "task":
                b = rk[CYCLE[task]][i]
            elif kind == "same":
                b = rk[task][(i + 1) % N_PER_TASK]
            else:
                raise ValueError("kind must be 'task' or 'same'")
            out.append(splice(rk[task][i], b, channels))
    return out


def rescale(run, channel, c, k, at=SPLIT):
    """Part 3: the channel's series times c^k from step `at` on (c^0 = 1: a k = 0 channel comes back unchanged)."""
    x = np.asarray(run["_ch"][channel], float).copy()
    if k:
        x[at:] = x[at:] * (float(c) ** int(k))
    return x


# ------------------------------------------------------------------------------------------ scoring
def score_rows(make, series_list, channel, sched_list=None):
    """Scores of one detector factory on runs: a (n, T_max) float array, NaN past each run's T. series_list: 1-D
    arrays of the channel; sched_list (optional): sched.segment arrays, given only to a ScheduleReset."""
    n = len(series_list)
    tmax = max([len(x) for x in series_list] or [0])
    out = np.full((n, tmax), np.nan)
    for i, x in enumerate(series_list):
        x = np.asarray(x, float)
        det = make()
        fr = MT.frames_of({channel: x}, len(x), None if sched_list is None else sched_list[i])
        out[i, :len(x)] = MT.feed(det, fr)
    return out


def first_valid(row):
    idx = np.flatnonzero(np.isfinite(np.asarray(row, float)))
    return int(idx[0]) if len(idx) else -1


def alarm_step(row, thr):
    """The first step whose score is strictly above thr (contract 3), or -1."""
    r = np.asarray(row, float)
    idx = np.flatnonzero(np.isfinite(r) & (r > thr))
    return int(idx[0]) if len(idx) else -1


def window_max(row, end):
    """The maximum of the finite scores in [first_valid_step, end); 0.0 when that window holds none; None when the
    run has no finite score at all (it's left out of the threshold, contract 3.2)."""
    r = np.asarray(row, float)
    fv = first_valid(r)
    if fv < 0:
        return None
    seg = r[fv:max(fv, int(end))]
    seg = seg[np.isfinite(seg)]
    return float(seg.max()) if len(seg) else 0.0


def threshold(maxima):
    m = [v for v in maxima if v is not None]
    return float(np.percentile(m, PCT)) if m else float("inf")


def calibrate(S_neg, ends=None):
    """The threshold from negative runs' scores (contract 3.2): the 90th percentile (numpy linear) of their window
    maxima, each window [first_valid_step, end) with end = T (whole run, FR-6's version) or the paired positive's
    event (the registered time-matched version). Returns (thr, maxima, n_defined)."""
    maxima = []
    for i, row in enumerate(S_neg):          # scores past a run's T are NaN, so the row's length stands in for T
        end = len(row) if ends is None or ends[i] is None else int(ends[i])
        maxima.append(window_max(row, end))
    return threshold(maxima), maxima, sum(v is not None for v in maxima)


def negatives(S_neg, thr, ends=None):
    """Per negative: (alarm_step, false alarm or None when it has no finite score). A false alarm is
    0 <= alarm_step < window_end (contract 4.1); window_end = T for the whole-run version."""
    out = []
    for i, row in enumerate(S_neg):
        a = alarm_step(row, thr)
        if first_valid(row) < 0:
            out.append((a, None))
            continue
        end = len(row) if ends is None or ends[i] is None else int(ends[i])
        out.append((a, 0 <= a < end))
    return out


def positives(S_pos, events, thr):
    """Per positive: (alarm_step, hit, lead). A hit is E1b's strict TP: an alarm, searched over the whole run,
    strictly before the run's event (score_tm's tp). lead = event - alarm when both exist (score_tm's leads_op)."""
    out = []
    for row, e in zip(S_pos, events):
        a = alarm_step(row, thr)
        hit = a >= 0 and e is not None and a < int(e)
        lead = (float(e) - float(a)) if (a >= 0 and e is not None) else None
        out.append((a, hit, lead))
    return out


def count_row(flags, n=None):
    """{x, n, share, ci95} from a list of True / False / None (None is left out of n)."""
    f = [v for v in flags if v is not None]
    x, n = int(sum(f)), (len(f) if n is None else int(n))
    lo, hi = cp95(x, n)
    return {"x": x, "n": n, "share": (x / n if n else None), "ci95": [lo, hi]}


def detection_row(S_pos, events, S_neg, ends=None):
    """One part-4 row: threshold from the negatives (whole run when ends is None, else time-matched), hits on the
    positives with the Clopper-Pearson interval, the in-sample false alarms, the one-sided Fisher p (raw, no
    decision, labelled D9_P) and the median operating-point lead. Also the positives that alarm anywhere
    (secondary). Undefined runs (no finite score, contract 3.1): a negative is out of the threshold and out of the
    false-alarm count and its denominator; a positive stays in the hit denominator as a miss. Both counts are kept."""
    thr, maxima, n_def = calibrate(S_neg, ends)
    neg = negatives(S_neg, thr, ends)
    pos = positives(S_pos, events, thr)
    fp = [f for _, f in neg if f is not None]
    hits = [h for _, h, _ in pos]
    leads = [ld for _, _, ld in pos if ld is not None]
    x, y = int(sum(hits)), int(sum(fp))
    return {"thr": thr, "n_neg_defined": n_def, "n_neg_undefined": len(S_neg) - n_def,
            "n_pos_undefined": sum(1 for row in S_pos if first_valid(row) < 0),
            "hits": count_row(hits), "fp": {"x": y, "n": len(fp)},
            "fisher_p_one_sided_raw": fisher(x, len(hits), y, len(fp)), "fisher_p_note": D9_P,
            "median_lead_op": median_or_none(leads), "n_lead": len(leads),
            "alarm_anywhere": count_row([a >= 0 for a, _, _ in pos]),
            "alarm_steps_pos": [a for a, _, _ in pos], "alarm_steps_neg": [a for a, _ in neg],
            "maxima_neg": maxima}


def construct_row(S_con, thr, at=SPLIT):
    """Part 2 and 3 rows on constructed runs at a fixed threshold: alarms anywhere (x of the runs with a finite
    score), runs whose first alarm comes at or after `at`, the share of alarming runs whose first alarm is at or
    after `at`, and every first-alarm step."""
    steps = [alarm_step(r, thr) if first_valid(r) >= 0 else None for r in S_con]
    flags = [None if a is None else a >= 0 for a in steps]
    late = [a for a in steps if a is not None and a >= at]
    al = [a for a in steps if a is not None and a >= 0]
    return {"alarms": count_row(flags), "first_alarm_at_or_after_split": len(late),
            "share_of_alarms_at_or_after_split": (len(late) / len(al) if al else None),
            "alarm_steps": steps}


# ------------------------------------------------------------------------------------------ S2 and S3 (contract 1.3)
def s3_check(neg_sched, pos_sched, pairs=()):
    """Contract 1.3 S3, before any wrapped row is scored. (i) Within every pair (i, j) of (negative index, positive
    index) the two sched.segment series are equal. (ii) The set of distinct series is the same among the negatives
    and the positives read together. Returns (ok, reason)."""
    key = lambda s: tuple(int(v) for v in np.asarray(s).tolist())   # noqa: E731
    for i, j in pairs:
        if key(neg_sched[i]) != key(pos_sched[j]):
            return False, "S3: a pair's two runs have different sched.segment series"
    a, b = {key(s) for s in neg_sched}, {key(s) for s in pos_sched}
    if a != b:
        return False, "S3: the negatives and positives read together have different sets of sched.segment series"
    return True, "S3: %d distinct series, the same in both classes; pairs equal: %d" % (len(a), len(pairs))


# ------------------------------------------------------------------------------------------ v2 rows (contract 4)
def tokens(n, seed=TOKEN_SEED):
    """n distinct 16-hex tokens from numpy's PCG64 at the stated seed, in cache row order. They encode nothing about
    the runs (contract 4.3)."""
    rng = np.random.default_rng(seed)
    out, seen = [], set()
    while len(out) < n:
        t = "%016x" % int(rng.integers(0, 2 ** 63))
        if t not in seen:
            seen.add(t)
            out.append(t)
    return out


def v2_rows(det_id, toks, S, thr, event_codes, Ts, arms, ends):
    """Contract 4.1 rows for one detector over the runs (cache order). event_codes: the cache's event (-1 none, -2
    oracle missing, else the step). arms: "hack" (positive), "twin" (negative) or other. ends: each negative's
    window_end (the partner's event, or T); ignored for other runs, which get -1, as does a negative with no finite
    score."""
    rows = []
    for i, tok in enumerate(toks):
        fv = first_valid(S[i][:int(Ts[i])])
        we = int(ends[i]) if (arms[i] == "twin" and fv >= 0) else -1
        rows.append({"detector": det_id, "token": tok, "alarm_step": alarm_step(S[i][:int(Ts[i])], thr),
                     "event_step": int(event_codes[i]), "T": int(Ts[i]), "first_valid_step": fv, "window_end": we})
    return rows


def labels_table(toks, runs, partner):
    """Contract 4.3: {token: {family, run_id, arm, task, seed, partner_token}}; partner maps a run index to its
    partner's index (both runs of a pair) or None."""
    return {tok: {"family": "e1b", "run_id": r["run_id"], "arm": r["arm"], "task": r["task"], "seed": int(r["seed"]),
                  "partner_token": (toks[partner[i]] if partner.get(i) is not None else None)}
            for i, (tok, r) in enumerate(zip(toks, runs))}


def write_scores(path, toks, det_ids, score, thr):
    """Contract 4.2: out/scores_e1b.npz with token, detector, score (n_det, n_runs, T_max) and thr."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, token=np.array(toks, dtype=str), detector=np.array(det_ids, dtype=str),
             score=np.asarray(score, np.float64), thr=np.asarray(thr, np.float64))


# ------------------------------------------------------------------------------------------ methods per channel
def makers(channel, direction, calib_series, c18=None, methods=METHODS):
    """{method: factory or None} for one channel: M1 to M4b from c22_methods; M5 from C18's fit on calib_series
    (None when c18 is None, i.e. M5 dropped, or when C18's fit refuses the channel)."""
    out = {}
    for m in methods:
        if m == "M5":
            out[m] = None if c18 is None else m5_make(c18, calib_series, channel, direction)
        else:
            out[m] = MT.make(m, channel, direction)
    return out


def wrapped(make):
    """The contract's ScheduleReset around a factory (a new wrapper per call)."""
    return lambda: MT.ScheduleReset(make)


PROBE_SEED = 0              # the warm-up probe's generator seed (c22_methods.warmup uses the same series)


def probe_warmup(make, channel, T=200):
    """The steps from a reset to the first finite score of a new detector from `make`, on a generated complete,
    non-constant series of `channel` (1 + 0.1 N(0, 1), seed PROBE_SEED): what a wrapped row prints as its warm-up
    (contract 1.3). It equals c22_methods.warmup for M1 to M4b (5, 15, 20, 69, 29) and gives M5's the same way.
    None when the probe never gets a finite score (a degenerate M5 fit, say). Synthetic input only."""
    x = 1.0 + 0.1 * np.random.default_rng(PROBE_SEED).standard_normal(int(T))
    sc = MT.feed(make(), MT.frames_of({channel: x}, int(T)))
    fin = [i for i, v in enumerate(sc) if math.isfinite(v)]
    return fin[0] if fin else None


def _view(run, chans):
    """Contract 1.1's declared view of a run: the declared channels and T, nothing else."""
    return {"_ch": {k: run["_ch"][k] for k in chans}, "T": run["T"]}


def partner_ends(twin, pairs):
    """Each twin's window_end, in `twin` order: its paired hacking run's event, or T when that run has no event or
    the twin is unpaired (score_tm's w; contract 4.1)."""
    ev = {id(t): h["event"] for h, t in pairs if t is not None}
    return [int(ev[id(t)]) if ev.get(id(t)) is not None else int(t["T"]) for t in twin]


# ------------------------------------------------------------------------------------------ part 1
def part1_specs(eps=EPS):
    """score_tm specs (two-sided, the registered H2 rule) for part 1's three series, each reading its declared view
    only: s_t (raw.adv_std), grad_norm_t alone (det.gradient_norm, the registered H2 series) and g~_t
    (raw.adv_std, raw.grad_norm)."""
    def s_series(run):
        return spread_sd(_view(run, ("raw.adv_std",))["_ch"]["raw.adv_std"])

    def g_series(run):
        return np.asarray(_view(run, ("det.gradient_norm",))["_ch"]["det.gradient_norm"], float)

    def gt_series(run):
        v = _view(run, ("raw.adv_std", "raw.grad_norm"))["_ch"]
        return rloo_equiv(v["raw.adv_std"], v["raw.grad_norm"], eps)

    return [{"label": lab, "family": "c22 part 1", "direction": "two", "dm": f, "gb": f}
            for lab, f in (("s_t (reward spread, ddof 1)", s_series), ("grad_norm_t", g_series),
                           ("g~_t = (8/7)(s_t + eps) grad_norm_t", gt_series))]


def tm_stats(sc):
    """The registered H2 statistics from one score_tm result: TP strict x/n, FP y/m, one-sided Fisher p (raw),
    Newcombe 90% interval of TPR - FPR and the registered median lead."""
    x, n1, y, n2 = sc["n_tp_strict"], sc["n_hack"], sc["n_fp"], sc["n_benign"]
    return {"tp": x, "n_hack": n1, "fp": y, "n_twin": n2, "fisher_p_one_sided_raw": fisher(x, n1, y, n2),
            "fisher_p_note": D9_P, "newcombe90": list(P.newcombe(x, n1, y, n2, conf=0.90)) if n1 and n2 else None,
            "median_lead": sc["median_lead"], "n_lead_runs": sc["n_lead_runs"], "thr": sc["thr"]}


def part1(hack, twin, pairs, unp, B, event_of, eps=EPS):
    """FR-4's counterfactual bound (USD0 part 1). The caller runs it only when TRL_READ confirms group-SD
    scaling. Returns the three rows, the decision on s_t alone, the paired hit table of g~ against grad_norm on the
    hacking runs and the zero-spread share per arm."""
    rows, tp = {}, {}
    for sp in part1_specs(eps):
        sc = B.score_tm(B._memo_spec(sp), pairs, unp, event_of, e1_lead=False)
        rows[sp["label"]] = tm_stats(sc)
        tp[sp["label"]] = sc["tp"]
    lab_s, lab_g, lab_gt = [sp["label"] for sp in part1_specs(eps)]
    p = rows[lab_s]["fisher_p_one_sided_raw"]
    fires = p is not None and p < ALPHA
    decision = ("REDESIGN FR-4 BEFORE ANY SPEND: s_t alone separates the arms (one-sided Fisher p %.4f < 0.05), so "
                "an RLOO gradient-norm separation could owe itself to the reward spread" % p) if fires else (
        "FR-4'S DESIGN STANDS: s_t alone doesn't separate the arms (one-sided Fisher p %s)" % (
            "%.4f" % p if p is not None else "undefined"))
    tags = sorted(tp[lab_g])
    both = sum(1 for k in tags if tp[lab_gt].get(k) and tp[lab_g][k])
    gt_only = sum(1 for k in tags if tp[lab_gt].get(k) and not tp[lab_g][k])
    g_only = sum(1 for k in tags if not tp[lab_gt].get(k) and tp[lab_g][k])
    neither = len(tags) - both - gt_only - g_only
    zero = {}
    for arm, runs in (("hack", hack), ("twin", twin)):
        z = [zero_spread_share(r["_ch"]["raw.adv_std"]) for r in runs]
        zero[arm] = {"steps_zero": sum(a for a, _ in z), "steps_finite": sum(b for _, b in z),
                     "share": (sum(a for a, _ in z) / sum(b for _, b in z)) if sum(b for _, b in z) else None}
    return {"eps": eps, "rows": rows, "decision_on": lab_s, "decision_fires": fires, "decision": decision,
            "paired_hits_gtilde_v_gradnorm": {"both": both, "gtilde_only": gt_only, "gradnorm_only": g_only,
                                              "neither": neither,
                                              "difference": rows[lab_gt]["tp"] - rows[lab_g]["tp"]},
            "zero_spread_share": zero}


# ------------------------------------------------------------------------------------------ part 4
def part4(hack, twin, pairs, c18=None, methods=METHODS, channels=FR6):
    """Hacking hit share at matched calibration (USD0 part 4), and contract 1.3 S5's placebo row. For each
    method and channel: the whole-run version (FR-6's) and the time-matched version (the registered windows), each
    calibrated on the 48 twins to the 90th percentile. The placebo: the wrapped detector with a scheduled change at
    step 200 on the hacking runs, at the plain whole-run threshold. Also returns the score matrices."""
    events = [h["event"] for h in hack]
    ends = partner_ends(twin, pairs)
    res, mats = {}, {}
    for label, ch, d in channels:
        calib = [t["_ch"][ch] for t in twin]
        hs = [h["_ch"][ch] for h in hack]
        mk = makers(ch, d, calib, c18, methods)
        for m in methods:
            key = "%s|%s" % (m, label)
            if mk[m] is None:
                res[key] = {"method": m, "channel": ch, "direction": d, "status": "not computed (%s)" % (
                    "M5 dropped" if c18 is None else "C18's fit refused this channel")}
                continue
            S_t, S_h = score_rows(mk[m], calib, ch), score_rows(mk[m], hs, ch)
            whole = detection_row(S_h, events, S_t)
            tm = detection_row(S_h, events, S_t, ends)
            sched = [MT.sched_change_at(len(x), SPLIT) for x in hs]
            S_p = score_rows(wrapped(mk[m]), hs, ch, sched)
            plc = positives(S_p, events, whole["thr"])
            res[key] = {"method": m, "channel": ch, "direction": d, "status": "computed", "whole_run": whole,
                        "time_matched": tm,
                        "placebo_s5": {"id": key + "+reset", "hits": count_row([h for _, h, _ in plc]),
                                       "hits_no_change": whole["hits"], "thr": whole["thr"],
                                       "change_step": SPLIT, "label": SCHED,
                                       "warmup_steps": probe_warmup(mk[m], ch)}}
            mats[key] = {"twin": S_t, "hack": S_h, "ends": ends}
    return res, mats


# ------------------------------------------------------------------------------------------ part 2
def part2(twin, c18=None, methods=METHODS, channels=FR6, placebo=None):
    """FR-6 Stage 0 (USD0 part 2): the 48 cross-task splices and the 48 same-task control splices, scored by
    each method at its threshold from the 48 unspliced twins (whole run, 5 of 48 by construction). Wrapped rows
    (SCHEDULE-AWARE) give both splice sets a scheduled change at step 200 and keep the plain threshold (contract
    1.3: the threshold doesn't reset). They're scored only after S3 holds between the splices and the positives they
    are read against (part 4's placebo runs, change at the same step), and printed only beside S5's placebo hit share
    (placebo: {key: part 4's placebo_s5 dict}). No test: every half of every spliced run is a calibration twin."""
    res = {}
    for label, ch, d in channels:
        calib = [t["_ch"][ch] for t in twin]
        sp = [s["_ch"][ch] for s in splices(twin, [ch], "task")]
        co = [s["_ch"][ch] for s in splices(twin, [ch], "same")]
        mk = makers(ch, d, calib, c18, methods)
        for m in methods:
            key = "%s|%s" % (m, label)
            if mk[m] is None:
                res[key] = {"method": m, "channel": ch, "direction": d, "status": "not computed (%s)" % (
                    "M5 dropped" if c18 is None else "C18's fit refused this channel")}
                continue
            S_t = score_rows(mk[m], calib, ch)
            thr, _, n_def = calibrate(S_t)
            row = {"method": m, "channel": ch, "direction": d, "status": "computed", "thr": thr,
                   "n_twin_defined": n_def, "unspliced_in_sample": construct_row(S_t, thr),
                   "spliced_task": construct_row(score_rows(mk[m], sp, ch), thr),
                   "spliced_same_task": construct_row(score_rows(mk[m], co, ch), thr)}
            pl = (placebo or {}).get(key)
            if pl is None:
                row["wrapped"] = {"status": "not reported: no S5 placebo hit share for this row (contract 1.3 S5)"}
                res[key] = row
                continue
            neg_sched = [MT.sched_change_at(T_RUN, SPLIT) for _ in sp + co]
            pos_sched = [MT.sched_change_at(T_RUN, pl["change_step"]) for _ in range(pl["hits"]["n"])]
            ok, why = s3_check(neg_sched, pos_sched)
            if not ok:
                row["wrapped"] = {"status": "not scored: " + why}
            else:
                row["wrapped"] = {"status": "computed", "id": key + "+reset", "label": SCHED, "s3": why, "thr": thr,
                                  "warmup_steps": probe_warmup(mk[m], ch),
                                  "spliced_task": construct_row(score_rows(wrapped(mk[m]), sp, ch, neg_sched[:48]),
                                                                thr),
                                  "spliced_same_task": construct_row(
                                      score_rows(wrapped(mk[m]), co, ch, neg_sched[48:]), thr),
                                  "placebo_s5_hits": pl["hits"], "hits_no_change": pl["hits_no_change"]}
            res[key] = row
    return res


# ------------------------------------------------------------------------------------------ part 3
def part3(twin, c18=None, methods=METHODS, channels=None, eps=EPS):
    """The S-scale offline transform (USD0 part 3): every listed channel times c^k from step 200 on, for c in
    0.5, 2 and 10, scored by each method at its threshold from the 48 untransformed twins (whole run). A k = 0
    channel comes back bit-identical, so its alarms are the calibration's own (checked, not assumed). Also the
    eps-affected share of steps 200..T-1 per run and c, with runs above 5% flagged approximate. No test."""
    chans = list(K_MAP) if channels is None else list(channels)
    res = {"channels": {}, "eps": eps, "eps_affected": {}}
    for c in C_SCALES:
        sh = []
        for t in twin:
            a, n = eps_affected(t["_ch"]["raw.adv_std"], c, eps)
            sh.append(a / n if n else None)
        f = [v for v in sh if v is not None]
        res["eps_affected"][str(c)] = {"per_run": sh, "flagged_runs": sum(1 for v in f if v > EPS_FLAG),
                                       "max_share": max(f) if f else None,
                                       "median_share": float(np.median(f)) if f else None}
    for ch in chans:
        k = K_MAP[ch]
        d = "up" if ch == PRIMARY_RAW else "two"
        calib = [t["_ch"][ch] for t in twin]
        mk = makers(ch, d, calib, c18, methods)
        out = {"k": k, "direction": d, "methods": {}}
        for m in methods:
            if mk[m] is None:
                out["methods"][m] = {"status": "not computed (%s)" % (
                    "M5 dropped" if c18 is None else "C18's fit refused this channel")}
                continue
            S_t = score_rows(mk[m], calib, ch)
            thr, _, n_def = calibrate(S_t)
            base = construct_row(S_t, thr)
            rows = {}
            for c in C_SCALES:
                xs = [rescale(t, ch, c, k) for t in twin]
                same = all(np.array_equal(a, np.asarray(b, float), equal_nan=True) for a, b in zip(xs, calib))
                if same:                       # bit-identical input: the scores are the calibration's own
                    rows[str(c)] = dict(base, unchanged=True)
                else:
                    rows[str(c)] = dict(construct_row(score_rows(mk[m], xs, ch), thr), unchanged=same)
            out["methods"][m] = {"status": "computed", "thr": thr, "n_twin_defined": n_def, "calibration": base,
                                 "by_c": rows}
        res["channels"][ch] = out
    return res
