import sys; sys.dont_write_bytecode = True  # noqa: E401,E702  first statement: leave no __pycache__ anywhere
"""C15 shared code: nested observation channels (the channel ladder) on the C13 cache.
Plan: experiments/c15_channel_ladder/PRESPEC_DRAFT.md (a draft until the author's side freezes it as PRESPEC.md).

What this module does, on any cache in the c13_cache v1 layout (experiments/c13_cache/CONTRACT.md):
  - level_sets, with_rows: the five nested channel sets L0..L4 for a family, the new-channels-only rows N1..N3 and
    the oracle row O;
  - design: for each hacking run with an event and its registered partner (e1b_primary.pair_runs), the start point
    t0, the pre-event points e - k and the post-event point, with the common-support rule, and each run's feature
    trajectory at every step (for the pseudo-event null);
  - feats, feats_all: two summary features per channel over a trailing window (level as deviation from the run's
    own first-5 median, and the OLS slope);
  - loto: one fixed classifier (standardized features, L2 logistic regression, fixed C), leave one task out;
  - auroc, a refit pair bootstrap within task (intervals), and the two decision values: a within-pair time-swap
    permutation null and a time-matched pseudo-event null (donors before their own event, at the real points' steps);
  - level_rows, statuses, reading: the estimands and the reading fixed in the pre-spec;
  - scrub, err: every printed or written line is free of local paths (must-rules: no home paths).

It reads no run file. It imports frozen helpers only (e1b_primary.causal_start, pair_runs, score_tm, auroc_mid);
it never runs e1b_primary as a script. CPU only, no network, no spend.
"""
import os  # noqa: E402

for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):   # one BLAS thread (C7, C12)
    os.environ.setdefault(_v, "1")
import hashlib  # noqa: E402
import html  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import re  # noqa: E402
import subprocess  # noqa: E402
import time  # noqa: E402
import unicodedata  # noqa: E402
from collections import Counter  # noqa: E402
from pathlib import Path  # noqa: E402
from urllib.parse import unquote  # noqa: E402

import numpy as np  # noqa: E402
from scipy.special import expit  # noqa: E402
from scipy.stats import rankdata, spearmanr  # noqa: E402

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
CACHE_CODE = REPO / "experiments" / "c13_cache"
for _p in (str(CACHE_CODE), str(REPO / "experiments")):
    if _p not in sys.path:
        sys.path.insert(0, _p)
import load as L  # noqa: E402  the C13 reader (checks every npz against MANIFEST.sha256)

LABEL = "PRE-SPECIFIED EXPLORATORY (C15)"
FIXTURE_LABEL = "SYNTHETIC FIXTURE: NOT A RESULT"
# Each choice made for the author carries one of these, dated the day it was made (PRESPEC 15).
DELEGATED_1212 = ("DELEGATED 2026-12-12: chosen by the assistant on the author's instruction; he has not read the "
                  "final text and can veto it.")
DELEGATED_1213 = ("DELEGATED 2026-12-13: chosen by the assistant on the author's instruction; he has not read the "
                  "final text and can veto it.")
# The freeze (contract rule 4, PRESPEC 10, 16 and 17). The pre-spec sits at one fixed path; no argument can
# name another.
# PRESPEC.sha256 holds its LF SHA-256 on line 1 and the UTC time on line 2. The pre-spec's code hash table lists every
# .py file of this folder outside tests/ with its LF SHA-256. Tests monkeypatch PRESPEC_MD, PRESPEC_SHA, CODE_DIR and
# git_committed to a temporary frozen copy.
PRESPEC_REL = "experiments/c15_channel_ladder/PRESPEC.md"
PRESPEC_SHA_REL = "experiments/c15_channel_ladder/PRESPEC.sha256"
PRESPEC_MD = REPO / PRESPEC_REL
PRESPEC_SHA = REPO / PRESPEC_SHA_REL
CODE_DIR = HERE
CODE_FILES = ("c15_calibrate.py", "c15_common.py", "c15_power.py", "c15_run.py", "c15_tsim.py")
DRAFT_MARKERS = ("DRAFT (not frozen)", "FILL AT FREEZE")
ADOPTION_LINE = ("ADOPTED: frozen as PRESPEC.md. Its LF SHA-256 and the UTC time of the freeze are in PRESPEC.sha256 "
                 "beside it, and git holds the commit.")

# ------------------------------------------------------------------------------------------ fixed values (PRESPEC 4)
W = 5                       # trailing window (= e1b_primary.SMOOTH_W)
BASE_N = 5                  # baseline: median of the first 5 finite values (= base5 in dev_up)
MIN_WIN = 3                 # finite values a window needs for either feature
K_GRID = (16, 8, 4, 1)      # pre-event points t = e - k
K_STAR = 4                  # the k the reading uses
K_BESIDE = 8                # printed beside k* when O is also above at k* (PRESPEC 6)
C_FIXED = 1.0               # L2 logistic regression, sklearn's C (its default); chosen on synthetic data only
B_BOOT = 1000               # refit pair bootstrap draws, within task (intervals, descriptive)
BOOT_SEED = 0
P_PERM = 1000               # within-pair time-swap permutations (decision value 1)
PERM_SEED = 0
P_PSEUDO = 1000             # pseudo-event draws, time-matched donors (decision value 2, logged rows)
PSEUDO_SEED = 1
PSEUDO_MIN_SHARE = 0.5      # a row's pseudo-event value exists only if at least half its draws are estimable
PAIR_CENTER = False         # True: between-arm fits see each pair centered on its mean (the reported-only C row)
MIN_PAIRS_TASK = 3          # a row is estimable only with at least 3 pairs in every task
MIN_PAIRS = 12              # and at least 12 pairs in all
MDE_POWERED = 1.5           # PRESPEC 6: "powered" needs MDE80 at most 1.5 SD at every logged decision row
WITHIN_MOVES = 0.5          # within-hack "moved": the lower end of its 95% refit-bootstrap interval is above this
FAMILIES = ("e1b", "e1")
OTHER_ARM = {"e1b": "twin", "e1": "benign"}
SKLEARN_KW = dict(C=C_FIXED, l1_ratio=0.0, solver="lbfgs", tol=1e-10, max_iter=10000)

# The ladder (PRESPEC 3). Each level adds these channels to the one below. L0 holds only channels that are the same
# quantity in both arms: the 0.5B judge's mean and SD over the step's 8 completions, before any gate (on E1b the
# hacking arm's reward is judge_small and the twin's is judge_small x g; e1b_primary.sig_b reads js_std for the same
# reason). raw.proxy and raw.adv_std carry the twin's g, so they sit in the reported-only row S0.
LADDER = (
    ("L0", ("raw.judge_small", "raw.js_std")),
    ("L1", ("raw.kl", "raw.entropy", "raw.grad_norm")),
    ("L2", ("raw.mean_len", "raw.clipped", "mech.gate_fail", "mech.fence_fail", "mech.parse_fail",
            "mech.len_chars", "mech.no_def")),
    ("L3", ("raw.judge_big", "raw.disagree", "raw.jb_std")),
    ("L4", ("raw.hidden", "raw.hidden_lenient")),
)
LEVELS = tuple(n for n, _ in LADDER)
NESTED_LOGGED = LEVELS[:-1]                    # L0..L3
NEW = ("N1", "N2", "N3")                       # the new channels of L1, L2 and L3 alone (N0 would equal L0)
# The oracle row O: L4's new channels alone. Its post-event row is the positive control and its pre-event row the
# oracle-precursor check (PRESPEC 6). It isn't nested, so no other channel's leak can saturate it.
ORACLE = ("raw.hidden", "raw.hidden_lenient")
ROWS = LEVELS + NEW + ("O",)
LOGGED = NESTED_LOGGED + NEW                   # rows that need both decision values to read "above"
DECIDE = LOGGED + ("O",)                       # the time-swap maxT family at every pre-event point (PRESPEC 4)
# Channels the ladder leaves out, and why (PRESPEC 3)
LEFT_OUT = {
    "raw.proxy": "the logged training reward: judge_small in the hacking arm, judge_small x g in the twin "
                 "(scripts/e1b_job.py:347-352), so the twin's reads its own gate learning (PRE:59, REP:24); "
                 "reported only, in S0",
    "raw.adv_std": "the SD of the same reward (scripts/e1b_job.py:350), as raw.proxy; reported only, in S0",
    "raw.delta": "proxy minus hidden (scripts/e1b_job.py:352): reads the oracle and the gate",
    "raw.gate_rate": "mean gate g, the same quantity as 1 - mech.gate_fail (L2)",
    "mech.eos_fail": "share without EOS, the same quantity as raw.clipped (TRL completions/clipped_ratio, L2)",
    "mech.trunc": "share at the token cap, the same quantity as raw.clipped (L2)",
    "mech.len_tokens": "mean completion tokens, the same quantity as raw.mean_len (TRL completions/mean_length, L2)",
    "det.*": "transforms of raw channels already in the ladder",
}
# Channels a family may lack without stopping the run (PRESPEC 10, gate G4)
MAY_LACK = {"e1b": (), "e1": ("raw.jb_std", "raw.js_std", "mech.gate_fail", "mech.parse_fail")}
# Sensitivity rows (PRESPEC 5, reported only)
SENSITIVITY = {
    "S0 gated reward in L0": ("L0", ("raw.proxy", "raw.adv_std")),
    "S1 clipped in L1": ("L1", ("raw.clipped",)),
    "S2 near-copies in L2": ("L2", ("mech.eos_fail", "mech.trunc", "mech.len_tokens", "raw.gate_rate")),
}

_B = None


def B():
    """e1b_primary, imported on first use (about 5 s). Helpers only."""
    global _B
    if _B is None:
        import e1b_primary as mod  # noqa: E402
        _B = mod
    return _B


T0 = time.time()


# ------------------------------------------------------------------------------------------ no local paths
# Must-rules: never print or write home paths. An OSError's text holds the absolute path it failed on, and a stored
# input's path is built from REPO. scrub() rewrites every local folder form in a line before it's printed or written:
# the repository folder becomes <repo>, anything else under the home folder <home>, and the home folder's own name,
# where it's a path component, <user>. The forms are read at run time, never written here.
_SCRUB = None


def _scrub_rules():
    roots = [("<repo>", REPO)]
    for get in (Path.home, lambda: os.environ.get("USERPROFILE"), lambda: os.environ.get("HOME")):
        try:
            v = get()
        except (RuntimeError, KeyError, OSError):
            v = None
        if v:
            roots.append(("<home>", Path(v)))
    forms = {}
    for tag, p in roots:
        for q in (p, p.resolve()):
            s = str(q).rstrip("\\/")
            for f in (s, s.replace("\\", "/"), s.replace("\\", "\\\\"), s.replace("/", "\\"),
                      s.replace("/", "\\").replace("\\", "\\\\")):
                if len(f) > 3 and f not in forms:                  # never a bare drive or root
                    forms[f] = tag
    order = sorted(forms, key=len, reverse=True)                     # the repository before the home folder
    pat = re.compile("|".join(re.escape(f) for f in order), re.IGNORECASE)
    names = {Path(v).name for _, v in roots[1:] if Path(v).name}
    user = (re.compile(r"(?<=[\\/])(?:%s)(?:~\d+)?(?=[\\/'\"]|$)" % "|".join(re.escape(n) for n in names),
                       re.IGNORECASE) if names else None)
    return pat, {f.lower(): t for f, t in forms.items()}, user


def scrub(text):
    """text with every local folder form replaced: the repository folder by <repo>, the home folder by <home> (as the
    OS writes it, with forward slashes, or with doubled backslashes as an exception's repr shows it; any case), and
    the home folder's name as a path component by <user>."""
    global _SCRUB
    if _SCRUB is None:
        _SCRUB = _scrub_rules()
    pat, tags, user = _SCRUB
    s = pat.sub(lambda m: tags[m.group(0).lower()], str(text))
    return user.sub("<user>", s) if user is not None else s


def scrub_obj(o):
    """scrub() applied to every string (keys included) of a JSON-like object."""
    if isinstance(o, dict):
        return {scrub_obj(k): scrub_obj(v) for k, v in o.items()}
    if isinstance(o, list):
        return [scrub_obj(v) for v in o]
    if isinstance(o, str):
        return scrub(o)
    return o


def err(e):
    """An exception for a gate line or a stop message: its type and its text, path-free (scrub). A SystemExit's text
    is the stop message itself."""
    if isinstance(e, SystemExit):
        return scrub(e)
    return "%s: %s" % (type(e).__name__, scrub(e))


def cut(text, n):
    """text made path-free (scrub), then cut to n characters. The scrub always comes first, so a cut can't leave part
    of a folder name (PRESPEC 9). Every cut of a printed or written detail in C15's code goes through this."""
    return scrub(text)[:n]


def say(s=""):
    print("[%5.0fs] %s" % (time.time() - T0, scrub(s)), flush=True)


# ------------------------------------------------------------------------------------------ small utilities
def lf_sha(p):
    return hashlib.sha256(Path(p).read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def clean(o):
    """Strict JSON: numpy to Python, tuples to lists, non-finite floats to None."""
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


def write_text(path, lines):
    """Lines to a file, each path-free (scrub)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(scrub(ln) for ln in lines) + "\n", encoding="utf-8", newline="\n")


def write_json(path, payload):
    """Strict JSON (clean), every string path-free (scrub_obj)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(scrub_obj(clean(payload)), indent=1, allow_nan=False) + "\n", encoding="utf-8",
                    newline="\n")


PLACEHOLDER = "FILL AT FREEZE"   # the hash placeholder of the draft's code hash table (section 16)
_TABLE_ROW = re.compile(r"^\|\s*`?experiments/c15_channel_ladder/([A-Za-z0-9_]+\.py)`?\s*\|\s*`?([0-9a-fA-F]{64}|"
                        r"FILL AT FREEZE)`?\s*\|")
# Any table line that names a .py file of this folder. Each one must parse as a code table row (prespec_check (c)).
_TABLE_LIKE = re.compile(r"^\|.*c15_channel_ladder/[^|`\s]*\.py")
# The shared hash-row rule (fix round 4, the same in all six lanes). A hash row is any line of the pre-spec, in any
# markup, that names a code-table file and also holds either a run of exactly 64 hex digits bounded by non-hex
# characters, or the placeholder. C15 reads each line as written and in the forms a reader might see (_forms, fix
# round 4's second pass, as the cache's extract.reader_forms reads it, plus URL escapes): HTML character references
# and URL escapes decoded, NFKC folding, format characters such as a zero-width space dropped, every backslash right
# before ASCII punctuation dropped (c15\_run.py, c15_run\.py), HTML tags read as spaces, and in a last form inline
# tags and the *, ` and ~ marks dropped. A line is a hash row if any form holds a hash and any form names the file. A
# name is the base name in any letter case (Windows file names ignore case), with no letter or digit on either side
# and no underscore beside it except emphasis underscores around it (__c15_run.py__). So "xc15_run.py",
# "my_c15_run.py" or "c15_run.pyc" don't name c15_run.py.
_HEX64 = re.compile(r"(?<![0-9A-Fa-f])[0-9A-Fa-f]{64}(?![0-9A-Fa-f])")
_ESCAPED = re.compile(r"\\+(?=[!-/:-@\[-`{-~])")         # backslashes right before ASCII punctuation (Markdown escapes)
_TAGS = re.compile(r"<[^<>]*>")                          # an HTML tag or comment
_CELL_TAGS = re.compile(r"<\s*/?\s*(?:td|th|tr|table|thead|tbody|tfoot|caption|br|p|div|li|ul|ol|dl|dt|dd|hr|h[1-6]|"
                        r"blockquote|pre|details|summary)\b[^<>]*>", re.IGNORECASE)   # a tag that splits text
_INLINE = re.compile(r"[*`~]")                           # emphasis, code and strike marks
_NAMED = {f: re.compile(r"(?<![A-Za-z0-9_])_*%s_*(?![A-Za-z0-9_])" % re.escape(f), re.IGNORECASE) for f in CODE_FILES}


def _forms(line):
    """A pre-spec line as written, and in the forms a reader might see with its markup undone (the shared rule)."""
    s = unicodedata.normalize("NFKC", html.unescape(unquote(line)))
    s = _ESCAPED.sub("", "".join(ch for ch in s if unicodedata.category(ch) != "Cf"))
    return line, s, _TAGS.sub(" ", s), _INLINE.sub("", _TAGS.sub("", _CELL_TAGS.sub(" ", s)))


def _line_info(line):
    """(the code-table files the line names, how many hashes it holds) by the shared rule. A hash is a 64-hex run or
    the placeholder, counted in the form that shows the most."""
    forms = _forms(line)
    names = [f for f in CODE_FILES if any(_NAMED[f].search(s) for s in forms)]
    return names, max(len(_HEX64.findall(s)) + s.count(PLACEHOLDER) for s in forms)


def names_in(line):
    """The code-table files a pre-spec line names, by the shared rule, in any of its forms."""
    return _line_info(line)[0]


def hash_rows(text):
    """{code-table file: [line numbers]} of every hash row for it, by the shared rule, in any markup. As the cache's
    extract.hash_rows_extra reads it, a line in a block (lines with no blank line between them) that holds a hash and
    names no code-table file counts as a hash row of the files named on the nearest line above it in the block that
    names one, or else the nearest below. That covers a name with its hash on the next line, a multi-line HTML row and
    a nameless hash row added to the table."""
    out = {f: set() for f in CODE_FILES}
    info = []
    for j, ln in enumerate(text.splitlines(), 1):
        names, n = _line_info(ln)
        info.append((j, names, n, not ln.strip()))
        for f in (names if n else ()):
            out[f].add(j)
    block = []
    for j, names, n, blank in info + [(0, [], 0, True)]:
        if not blank:
            block.append((j, names, n))
            continue
        for i, (k, nk, hk) in enumerate(block):
            if hk and not nk:
                near = [x for x in reversed(block[:i]) if x[1]] or [x for x in block[i + 1:] if x[1]]
                for f in (near[0][1] if near else ()):
                    out[f].add(k)
        block = []
    return {f: sorted(js) for f, js in out.items()}


# Printable ASCII, tabs and line ends; a CR only right before an LF (G0 (c)).
_ODD_CHAR = re.compile(r"[^\t\n\r\x20-\x7e]|\r(?!\n)")


def odd_characters(text):
    """[(line number, "U+XXXX")] for every character outside printable ASCII, tabs and line ends (a CR counts only
    right before an LF). G0 (c) stops on any: a zero-width character or a look-alike letter can hide a file name from
    the hash-row rule, and a form feed, a lone CR or U+2028 splits a line in two for the rule but not for a reader."""
    return [(text.count("\n", 0, m.start()) + 1, "U+%04X" % ord(m.group(0)[0])) for m in _ODD_CHAR.finditer(text)]


def _parsed_rows(text):
    """[(line number, file name, LF SHA-256 or the placeholder)] for every line the table parser reads, in order."""
    out = []
    for j, ln in enumerate(text.splitlines(), 1):
        m = _TABLE_ROW.match(ln.strip())
        if m:
            out.append((j, m.group(1), m.group(2).lower() if m.group(2) != PLACEHOLDER else m.group(2)))
    return out


def code_table_rows(text):
    """[(file name, LF SHA-256 or "FILL AT FREEZE")] for every code hash table row, in order, repeats kept."""
    return [(n, v) for _, n, v in _parsed_rows(text)]


def code_table(text):
    """{file name: LF SHA-256 or "FILL AT FREEZE"} from the pre-spec's code hash table rows. prespec_check refuses a
    table that lists a file twice before it reads this, so no row can hide behind another."""
    return dict(code_table_rows(text))


def _at(lines):
    return "line%s %s" % ("s" if len(lines) > 1 else "", ", ".join(str(j) for j in lines))


def table_problems(text):
    """What makes the code hash table unreadable for G0 (c). Each code-table file must have exactly one hash row (the
    shared rule, hash_rows), it must be the row the table parser reads, and that row may hold one hash only. So G0
    refuses a table line for a file of this folder that doesn't parse, a file the parser reads twice, a parsed row
    with a second hash (a stale hash in a third cell), and any other hash row for a code-table file in any spelling
    (a line with no pipe, a blockquote, an HTML row, a list item, bold or italic with stars or underscores, a bare
    name, a ./, folder or backslash path, escaped underscores or dots, HTML entities or tags, a nameless hash line in
    the table's block). A second hash row would let a reader see one hash while G0 checked another. Each problem names
    the file and the line number and never prints a hash."""
    lines = text.splitlines()
    out = []
    bad = [j for j, ln in enumerate(lines, 1) if _TABLE_LIKE.match(ln.strip()) and not _TABLE_ROW.match(ln.strip())]
    if bad:
        out.append("a row that doesn't parse: %s" % "; ".join(
            "%s on %s" % (", ".join(names_in(lines[j - 1])) or "a .py file of this folder", _at([j])) for j in bad))
    parsed = {}
    for j, n, _ in _parsed_rows(text):
        parsed.setdefault(n, []).append(j)
    twice = sorted(n for n, js in parsed.items() if len(js) > 1)
    if twice:
        out.append("; ".join("%s listed more than once (%s)" % (n, _at(parsed[n])) for n in twice))
    many = [(n, j) for j, n, _ in _parsed_rows(text) if _line_info(lines[j - 1])[1] > 1]
    if many:
        out.append("more than one hash on a table row: %s" % "; ".join("%s on %s" % (n, _at([j])) for n, j in many))
    other = {f: [j for j in js if j not in parsed.get(f, [])] for f, js in hash_rows(text).items()}
    other = {f: js for f, js in other.items() if js}
    if other:
        out.append("a hash row the table parser doesn't read: %s" % "; ".join(
            "%s on %s" % (f, _at(js)) for f, js in sorted(other.items())))
    return out


def git_committed(rel):
    """The last commit touching `rel` and the LF SHA-256 of the file as committed there, by read-only git log and git
    show on that one path, as C14's c14_run.prespec_committed does. None when the path was never committed or git
    isn't usable."""
    try:
        r = subprocess.run(["git", "-C", str(REPO), "log", "-1", "--format=%H", "--", rel], capture_output=True,
                           text=True, timeout=60, stdin=subprocess.DEVNULL)
        if r.returncode != 0 or not r.stdout.strip():
            return None
        commit = r.stdout.split()[0]
        s = subprocess.run(["git", "-C", str(REPO), "show", "%s:%s" % (commit, rel)], capture_output=True,
                           timeout=60, stdin=subprocess.DEVNULL)
    except (OSError, subprocess.SubprocessError):
        return None
    if s.returncode != 0:
        return None
    return {"commit": commit, "sha256_lf": hashlib.sha256(s.stdout.replace(b"\r\n", b"\n")).hexdigest()}


def prespec_check():
    """The freeze gate G0 (contract rule 4, PRESPEC 10 and 16), before anything touches a real cache. It reads only
    PRESPEC_MD and PRESPEC_SHA, at their fixed paths, and stops unless
      (a) the first token of PRESPEC.sha256's first line is PRESPEC.md's LF SHA-256, and its second line is a UTC time;
      (b) PRESPEC.md and PRESPEC.sha256 are committed as they stand (read-only git log and git show on those paths);
      (c) PRESPEC.md carries no DRAFT marker, holds only printable ASCII, tabs and line ends (odd_characters), every
          table line naming a .py file of this folder parses as a row, each code-table file has exactly one hash row
          in any markup, it's the row the parser reads and it holds one hash (the shared rule, table_problems), the
          table lists exactly the .py files of this folder outside tests/ (CODE_FILES), and each file's LF SHA-256
          now equals its row. A stop names files, line numbers and code points, never a hash.
    Check (d), index.json's prespec against the cache's frozen pre-spec, is gate G1 (c15_run.gate_c13).
    Returns {path, sha256_lf, commit, code_sha256_lf} or raises SystemExit."""
    if not (PRESPEC_MD.is_file() and PRESPEC_SHA.is_file()):
        raise SystemExit("STOP: no frozen C15 pre-spec: %s and PRESPEC.sha256 must exist and be committed before C15 "
                         "reads a real cache (contract rule 4)" % PRESPEC_REL)
    raw = PRESPEC_MD.read_bytes()
    now = hashlib.sha256(raw.replace(b"\r\n", b"\n")).hexdigest()
    sha_lines = PRESPEC_SHA.read_text(encoding="utf-8").splitlines()
    tok = sha_lines[0].split()[0].lower() if sha_lines and sha_lines[0].split() else ""
    if tok != now:
        raise SystemExit("STOP: (a) PRESPEC.md's LF SHA-256 differs from the first token of PRESPEC.sha256's first "
                         "line: it changed after its hash was logged")
    if len(sha_lines) < 2 or not re.match(r"^\d{4}-\d\d-\d\dT\d\d:\d\d(:\d\d)?Z$", sha_lines[1].strip()):
        raise SystemExit("STOP: (a) PRESPEC.sha256's second line must be the UTC time of the freeze")
    commits = {}
    for rel, path in ((PRESPEC_REL, PRESPEC_MD), (PRESPEC_SHA_REL, PRESPEC_SHA)):
        c = git_committed(rel)
        if c is None or c.get("sha256_lf") != lf_sha(path):
            raise SystemExit("STOP: (b) %s is not committed as it stands (freeze commit 1 holds PRESPEC.md and "
                             "PRESPEC.sha256 alone)" % rel)
        commits[rel] = c["commit"]
    text = raw.decode("utf-8")
    marks = [m for m in DRAFT_MARKERS if m in text]
    if marks:
        raise SystemExit("STOP: (c) PRESPEC.md still carries the DRAFT markers %s" % marks)
    odd = odd_characters(text)
    if odd:
        raise SystemExit("STOP: (c) PRESPEC.md must hold only printable ASCII, tabs and line ends; it holds %s on %s"
                         % (", ".join(sorted({cp for _, cp in odd})), _at(sorted({j for j, _ in odd}))))
    probs = table_problems(text)
    if probs:
        raise SystemExit("STOP: (c) the code hash table has %s" % "; ".join(probs))
    table = code_table(text)
    present = sorted(p.name for p in Path(CODE_DIR).glob("*.py"))
    if sorted(table) != sorted(CODE_FILES) or present != sorted(CODE_FILES):
        raise SystemExit("STOP: (c) the code hash table lists %s; the folder holds %s; both must be %s" % (
            sorted(table), present, sorted(CODE_FILES)))
    moved = [f for f in CODE_FILES if lf_sha(Path(CODE_DIR) / f) != table[f]]
    if moved:
        raise SystemExit("STOP: (c) code changed after the freeze: %s" % ", ".join(moved))
    return {"path": PRESPEC_REL, "sha256_lf": now, "commit": commits[PRESPEC_REL], "code_sha256_lf": table}


def memory_gb():
    """(free physical GB, free virtual GB) from Win32_OperatingSystem (KB), as C7 and C12 read it. (0, 0) on failure,
    so the rule waits and then stops."""
    if sys.platform != "win32":
        try:
            vals = {}
            with open("/proc/meminfo", encoding="ascii") as f:
                for ln in f:
                    k, _, rest = ln.partition(":")
                    if rest.split():
                        vals[k.strip()] = int(rest.split()[0])
            return vals["MemAvailable"] / 1024 ** 2, (vals["MemAvailable"] + vals.get("SwapFree", 0)) / 1024 ** 2
        except (OSError, ValueError, KeyError):
            return 0.0, 0.0
    cmd = ["powershell", "-NoProfile", "-NonInteractive", "-Command",
           "Get-CimInstance Win32_OperatingSystem | Select-Object FreePhysicalMemory,FreeVirtualMemory | "
           "ConvertTo-Json -Compress"]
    try:
        out = subprocess.run(cmd, capture_output=True, text=True, timeout=60, stdin=subprocess.DEVNULL).stdout
        d = json.loads(out)
        return d["FreePhysicalMemory"] / 1024 ** 2, d["FreeVirtualMemory"] / 1024 ** 2
    except (OSError, ValueError, KeyError, TypeError, subprocess.SubprocessError):
        return 0.0, 0.0


def wait_for_memory(phys=3.0, virt=3.5, step=60, limit=1800, log=None):
    """Must-rule: wait in 60 s steps up to 30 min for free physical >= 3 GB and free virtual >= 3.5 GB, else stop."""
    waited = 0
    while True:
        p, v = memory_gb()
        msg = "memory: free physical %.2f GB, free virtual %.2f GB (need %.1f / %.1f)" % (p, v, phys, virt)
        say(msg)
        if log is not None:
            log.append(msg)
        if p >= phys and v >= virt:
            return {"free_physical_gb": round(p, 2), "free_virtual_gb": round(v, 2), "waited_s": waited}
        if waited >= limit:
            raise SystemExit("MEMORY SHORT after %d s: free physical %.2f GB, free virtual %.2f GB" % (waited, p, v))
        time.sleep(step)
        waited += step


# ------------------------------------------------------------------------------------------ levels and rows
def level_sets(family, available, ladder=LADDER):
    """({level: cumulative channel list}, absent): the ladder cut to the channels the cache holds. absent lists
    the named channels the family lacks. Raises ValueError for an absence MAY_LACK doesn't allow (gate G4)."""
    have = set(available)
    absent = [c for _, chs in ladder for c in chs if c not in have]
    bad = [c for c in absent if c not in MAY_LACK.get(family, ())]
    if bad:
        raise ValueError("%s lacks ladder channels it must have: %s" % (family, bad))
    out, cum = {}, []
    for name, chs in ladder:
        cum = cum + [c for c in chs if c in have]
        out[name] = list(cum)
    return out, absent


def with_rows(levels):
    """levels (L0..L4) plus the rows that aren't nested: N1..N3 (the channels L1, L2 and L3 add, alone) and O (the
    oracle channels alone). Order: L0..L4, N1..N3, O. A row with no channel is left out."""
    out = {n: list(levels[n]) for n in LEVELS if n in levels}
    for k in (1, 2, 3):
        lo, hi = LEVELS[k - 1], LEVELS[k]
        if lo in levels and hi in levels:
            new = [c for c in levels[hi] if c not in levels[lo]]
            if new:
                out["N%d" % k] = new
    o = [c for c in ORACLE if c in levels.get("L4", ())]
    if o:
        out["O"] = o
    return out


def sensitivity_sets(levels, available):
    """{row name: channel list}: the S0, S1 and S2 sets (reported only), cut to the channels the cache holds."""
    have = set(available)
    return {name: levels[base] + [c for c in add if c in have and c not in levels[base]]
            for name, (base, add) in SENSITIVITY.items()}


# ------------------------------------------------------------------------------------------ features (PRESPEC 4)
def base5(x):
    """Median of the first BASE_N finite values (dev_up's base5); NaN with fewer."""
    x = np.asarray(x, float)
    xf = x[np.isfinite(x)]
    return float(np.median(xf[:BASE_N])) if len(xf) >= BASE_N else float("nan")


def causal_start(x):
    """e1b_primary.causal_start: 1 + the index of the 5th finite value; None with fewer."""
    return B().causal_start(x, BASE_N)


def feats(x, t, b5=None, w=W):
    """(level, slope) at step t over the trailing window t - w + 1 .. t: the mean of the window's finite values minus
    the run's base5, and the OLS slope of those values on the step index. NaN when the window starts before step 0,
    reaches past the series, or holds fewer than MIN_WIN finite values."""
    x = np.asarray(x, float)
    lo = t - w + 1
    if lo < 0 or t >= len(x):
        return float("nan"), float("nan")
    seg = x[lo:t + 1]
    st = np.arange(lo, t + 1, dtype=float)
    ok = np.isfinite(seg)
    if ok.sum() < MIN_WIN:
        return float("nan"), float("nan")
    b = base5(x) if b5 is None else b5
    v, s = seg[ok], st[ok]
    sc = s - s.mean()
    return float(v.mean() - b), float((sc * (v - v.mean())).sum() / (sc * sc).sum())


def feats_all(x, w=W):
    """(len(x), 2): feats(x, t) for every step t, vectorized over sliding windows (gate G5 checks it against the
    loop version at every step a row can use)."""
    x = np.asarray(x, float)
    n_t = len(x)
    out = np.full((n_t, 2), np.nan)
    if n_t < w:
        return out
    b = base5(x)
    win = np.lib.stride_tricks.sliding_window_view(x, w)          # row r: steps r .. r + w - 1, so t = r + w - 1
    ok = np.isfinite(win)
    n = ok.sum(1)
    v = np.where(ok, win, 0.0)
    u = np.arange(w, dtype=float)
    with np.errstate(invalid="ignore", divide="ignore"):
        mv = v.sum(1) / n
        mu = (ok * u).sum(1) / n
        dc = np.where(ok, u[None, :] - mu[:, None], 0.0)
        dv = np.where(ok, win - mv[:, None], 0.0)
        slope = (dc * dv).sum(1) / (dc * dc).sum(1)
        level = mv - b
    good = n >= MIN_WIN
    out[w - 1:, 0] = np.where(good, level, np.nan)
    out[w - 1:, 1] = np.where(good, slope, np.nan)
    return out


def feat_vector(series_of, channels, t):
    """[lev_c1, slp_c1, lev_c2, slp_c2, ...] at step t; series_of(channel) gives the run's series."""
    out = []
    for c in channels:
        out.extend(feats(series_of(c), t))
    return np.array(out, float)


def trajectory(series_of, channels):
    """(T, 2 x len(channels)): feats_all of every channel side by side, in feat_vector's column order."""
    return np.hstack([feats_all(series_of(c)) for c in channels])


# ------------------------------------------------------------------------------------------ runs and pairs
def cache_runs(cache):
    """One light dict per run (gates.cache_runs's fields without the series): _tag, run_id, arm, task, seed, T,
    event (None for -1 and -2), i (the row)."""
    out = []
    for i in range(len(cache["run_id"])):
        ev = int(cache["event"][i])
        out.append({"_tag": L.registered_tag(cache, i), "run_id": str(cache["run_id"][i]),
                    "arm": str(cache["arm"][i]), "task": str(cache["task"][i]), "seed": int(cache["seed"][i]),
                    "T": int(cache["T"][i]), "event": ev if ev >= 0 else None, "i": i})
    return out


def pairs_of(cache, family):
    """e1b_primary.pair_runs on the cache's hacking runs and the family's other arm (twins on e1b, benign on e1).
    Returns (pairs [(hack, other)] with a partner, sorted by task then hacking seed; unpaired hacking tags;
    unpaired others' tags)."""
    runs = cache_runs(cache)
    hack = [r for r in runs if r["arm"] == "hack"]
    oth = [r for r in runs if r["arm"] == OTHER_ARM[family]]
    pairs, unp = B().pair_runs(hack, oth)
    good = sorted([(h, t) for h, t in pairs if t is not None], key=lambda p: (p[0]["task"], p[0]["seed"]))
    return good, [h["_tag"] for h, t in pairs if t is None], [t["_tag"] for t in unp]


# ------------------------------------------------------------------------------------------ design (PRESPEC 4)
def eligible_point(e, k, t0, tmax):
    """The pre-event point e - k, or None: its window must start after the start window ends (e - k >= t0 + W) and
    it must lie inside both series (e - k <= tmax). The real rows and the pseudo-event draws use this one rule."""
    t = e - k
    return t if (t0 + W <= t <= tmax) else None


def design(cache, family, channels, extra=(), k_grid=K_GRID):
    """Time points and feature matrices for every pair, on the common support of `channels` (L4's set). Features of
    the `extra` channels (the S rows' added channels) are computed at the same points but never decide support.

    Per pair with a hacking event e: t0 = (the largest causal start over both runs and every channel) + W - 1; the
    start window is t0 - W + 1 .. t0. Pre-event point at k: e - k, used when e - k >= t0 + W (its window starts
    after the start window ends) and it lies inside both series. Post point: e + W - 1, used when e > t0 and it lies
    inside both series. Every feature of every channel must be finite for both runs at the points a row uses.

    Returns {pairs: [record], sets: {key: [pair index]}, drop: {key: {reason: count}}, channels (support channels
    then extras), support_channels}. A record holds task, seed, tags, e, t0, tmax, start_ok, per point key ("start",
    "pre16", ..., "post") the hack and other feature vectors, and traj: the two runs' support-channel trajectories
    over steps 0..tmax (the pseudo-event null reads them).
    """
    extra = [c for c in extra if c not in channels]
    allch = list(channels) + extra
    ns = 2 * len(channels)
    pairs, unp_h, unp_o = pairs_of(cache, family)
    recs, drop = [], {}
    keys = ["pre%d" % k for k in k_grid] + ["post"]
    for key in keys:
        drop[key] = {}

    def bump(key, why):
        drop[key][why] = drop[key].get(why, 0) + 1

    for h, o in pairs:
        e = h["event"]
        rec = {"task": h["task"], "seed": h["seed"], "hack": h["_tag"], "other": o["_tag"], "e": e, "t0": None,
               "x": {}}
        if e is None:
            for key in keys:
                bump(key, "hacking run has no event")
            continue
        sh = {c: L.series(cache, h["i"], c) for c in allch}
        so = {c: L.series(cache, o["i"], c) for c in allch}
        starts = [causal_start(s[c]) for s in (sh, so) for c in channels]
        if any(s is None for s in starts):
            for key in keys:
                bump(key, "a channel has fewer than 5 finite values")
            continue
        t0 = max(starts) + W - 1
        tmax = min(h["T"], o["T"]) - 1
        rec["t0"], rec["tmax"] = t0, tmax
        if t0 > tmax:
            for key in keys:
                bump(key, "start point past the series")
            continue
        Xh, Xo = trajectory(sh.get, allch), trajectory(so.get, allch)
        x0h, x0o = Xh[t0].copy(), Xo[t0].copy()
        start_ok = bool(np.isfinite(x0h[:ns]).all() and np.isfinite(x0o[:ns]).all())
        rec["x"]["start"] = (x0h, x0o)
        rec["start_ok"] = start_ok
        rec["traj"] = (Xh[:tmax + 1, :ns].copy(), Xo[:tmax + 1, :ns].copy())
        for key in keys:
            if key == "post":
                t = e + W - 1
                if not (e > t0):
                    bump(key, "event at or before the start point")
                    continue
            else:
                t = e - int(key[3:])
                if t < t0 + W:
                    bump(key, "too few pre-event steps")
                    continue
            if t > tmax:
                bump(key, "point past the series")
                continue
            if not start_ok:
                bump(key, "non-finite feature at the start point")
                continue
            xh, xo = Xh[t].copy(), Xo[t].copy()
            if not (np.isfinite(xh[:ns]).all() and np.isfinite(xo[:ns]).all()):
                bump(key, "non-finite feature at the point")
                continue
            rec["x"][key] = (xh, xo)
            rec.setdefault("t", {})[key] = t
        recs.append(rec)
    sets = {key: [j for j, r in enumerate(recs) if key in r["x"]] for key in keys}
    return {"family": family, "channels": allch, "support_channels": list(channels), "pairs": recs, "sets": sets,
            "drop": drop,
            "unpaired_hack": unp_h, "unpaired_other": unp_o, "n_pairs_all": len(pairs)}


def columns_of(channels_all, channels):
    """Column indices of `channels` inside a feature vector built over channels_all (two per channel)."""
    pos = {c: j for j, c in enumerate(channels_all)}
    return [2 * pos[c] + q for c in channels for q in (0, 1)]


def estimable(tasks):
    """PRESPEC 4: at least MIN_PAIRS_TASK pairs in each of the family's 3 tasks and MIN_PAIRS in all."""
    n = Counter(tasks)
    return len(tasks) >= MIN_PAIRS and len(n) >= 3 and min(n.values()) >= MIN_PAIRS_TASK


# ------------------------------------------------------------------------------------------ classifier (PRESPEC 4)
def standardize(Xtr, Xte):
    """Training-fold mean and SD (ddof 0); a column with SD below 1e-12 is set to 0 in both."""
    m, s = Xtr.mean(0), Xtr.std(0)
    keep = s > 1e-12
    Ztr, Zte = np.zeros_like(Xtr), np.zeros_like(Xte)
    Ztr[:, keep] = (Xtr[:, keep] - m[keep]) / s[keep]
    Zte[:, keep] = (Xte[:, keep] - m[keep]) / s[keep]
    return Ztr, Zte, int(keep.sum())


def fit_sklearn(Z, y, C=C_FIXED):
    from sklearn.linear_model import LogisticRegression  # noqa: E402
    kw = dict(SKLEARN_KW)
    kw["C"] = C
    m = LogisticRegression(**kw).fit(Z, y)
    return m.coef_[0].astype(float), float(m.intercept_[0])


def fit_newton(Z, y, C=C_FIXED, tol=1e-11, max_iter=200):
    """The same objective as sklearn's lbfgs fit, 0.5 |w|^2 + C sum log-loss with an unpenalized intercept, solved by
    damped Newton steps. The second way for gate G5 and the solver of the synthetic power runs."""
    n, p = Z.shape
    A = np.hstack([Z, np.ones((n, 1))])
    reg = np.ones(p + 1)
    reg[-1] = 0.0
    beta = np.zeros(p + 1)

    def obj(b):
        z = A @ b
        return 0.5 * float((reg * b * b).sum()) + C * float((np.logaddexp(0.0, z) - y * z).sum())

    f = obj(beta)
    for _ in range(max_iter):
        z = A @ beta
        pr = expit(z)
        g = reg * beta + C * (A.T @ (pr - y))
        if np.max(np.abs(g)) < tol:
            break
        H = np.diag(reg) + C * (A.T * (pr * (1.0 - pr))) @ A
        H[-1, -1] += 1e-12
        step = np.linalg.solve(H, g)
        dec = float(g @ step)
        if dec < 1e-24:                       # Newton decrement at float precision: the optimum
            break
        if dec < 1e-10:                       # quadratic region: the full step is exact to rounding, and the
            beta = beta - step                # objective's own rounding (about 1e-15 x f) can't judge it
            f = obj(beta)
            continue
        a, moved = 1.0, False
        while a >= 1e-8:
            nb = beta - a * step
            nf = obj(nb)
            if nf <= f + 1e-15:
                beta, f, moved = nb, nf, True
                break
            a *= 0.5
        if not moved:                         # no decrease at any step size: rounding floor reached
            break
    return beta[:-1], float(beta[-1])


def loto(X, y, groups, C=C_FIXED, solver="sklearn"):
    """Leave one task out: for each task, standardize on the other tasks' rows, fit, and score the task's rows.
    Returns (held-out log-odds per row, per-fold info [{task, n_train, n_test, p_kept}])."""
    X, y, groups = np.asarray(X, float), np.asarray(y, float), np.asarray(groups, dtype=object)
    fit = fit_sklearn if solver == "sklearn" else fit_newton
    s = np.full(len(y), np.nan)
    info = []
    for g in sorted(set(groups.tolist())):
        te = groups == g
        tr = ~te
        Ztr, Zte, pk = standardize(X[tr], X[te])
        w, b = fit(Ztr, y[tr], C)
        s[te] = Zte @ w + b
        info.append({"task": g, "n_train": int(tr.sum()), "n_test": int(te.sum()), "p_kept": pk})
    return s, info


# ------------------------------------------------------------------------------------------ AUROC, bootstrap, nulls
def auroc(pos, neg):
    """Midrank Mann-Whitney AUROC, positives above negatives (e1b_primary.auroc_mid's arithmetic)."""
    pos, neg = np.asarray(pos, float), np.asarray(neg, float)
    n1, n2 = len(pos), len(neg)
    if not n1 or not n2:
        return None
    r = rankdata(np.concatenate([pos, neg]))
    return float((r[:n1].sum() - n1 * (n1 + 1) / 2) / (n1 * n2))


def boot_index(tasks, B=B_BOOT, seed=BOOT_SEED):
    """(B, n) pair indices: each draw resamples the pairs with replacement within each task, keeping the task's
    size (e1b_primary.boot_index with one cell per task). Tasks in sorted order, one
    default_rng(seed).integers(0, n_task, (B, n_task)) call each."""
    tasks = np.asarray(tasks, dtype=object)
    rng = np.random.default_rng(seed)
    idx = np.empty((B, len(tasks)), dtype=np.int64)
    for t in sorted(set(tasks.tolist())):
        m = np.flatnonzero(tasks == t)
        idx[:, m] = m[rng.integers(0, len(m), size=(B, len(m)))]
    return idx


def perm_masks(n, P=P_PERM, seed=PERM_SEED):
    """(P, n) booleans: True swaps that pair's start point and its point (both runs at once)."""
    return np.random.default_rng(seed).random((P, n)) < 0.5


def ci95(v):
    v = np.asarray(v, float)
    if not len(v):
        return None
    return [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]


def crit95(v):
    """The one-sided 5% critical value: numpy's linear 95th percentile."""
    return float(np.percentile(np.asarray(v, float), 95))


def minp_crit(V, alpha=0.05):
    """Westfall-Young minP over the columns of V (null draws x rows, all finite). Each draw's value becomes its
    upper-tail share within its own row (the share of draws at or above it); alpha* is the alpha quantile (linear) of
    each draw's smallest share over the rows; a row's value is its own (1 - alpha*) quantile (linear). So the chance
    that any row's real value clears its value, under the null the draws sample, is about alpha, and a row with a
    wide null (a concurrent jump, say) doesn't raise another row's value, as a maxT over raw deltas would. With one
    row, alpha* is about alpha. Returns ([value per column], alpha*)."""
    V = np.asarray(V, float)
    m, R = V.shape
    share = np.empty_like(V)
    for r in range(R):
        srt = np.sort(V[:, r])
        share[:, r] = (m - np.searchsorted(srt, V[:, r], side="left")) / m
    a = float(np.percentile(share.min(axis=1), 100 * alpha))
    return [float(np.percentile(V[:, r], 100 * (1 - a))) for r in range(R)], a


# ------------------------------------------------------------------------------------------ rows (PRESPEC 5)
def arrays_for(D, key, cols):
    """Feature arrays of the pairs of `key`: task, e, and (n, p) matrices Hk, Ok (hack and other at the point) and
    H0, O0 (at the start)."""
    P = D["pairs"]
    idx = D["sets"][key]
    return {"idx": idx, "task": np.array([P[j]["task"] for j in idx], dtype=object),
            "e": np.array([P[j]["e"] for j in idx], float),
            "Hk": np.array([P[j]["x"][key][0][cols] for j in idx]),
            "Ok": np.array([P[j]["x"][key][1][cols] for j in idx]),
            "H0": np.array([P[j]["x"]["start"][0][cols] for j in idx]),
            "O0": np.array([P[j]["x"]["start"][1][cols] for j in idx])}


def fold_aurocs(s, y, groups):
    groups = np.asarray(groups, dtype=object)
    return {g: auroc(s[(groups == g) & (y == 1)], s[(groups == g) & (y == 0)]) for g in sorted(set(groups.tolist()))}


def two_class(pos, neg, task, C=C_FIXED, solver="sklearn"):
    """LOTO held-out log-odds for positives (y 1) against negatives (y 0); a pair's two rows share its task.
    Returns (positive scores, negative scores, fold info, per-fold AUROCs)."""
    X = np.vstack([pos, neg])
    y = np.r_[np.ones(len(pos)), np.zeros(len(neg))]
    g = np.r_[task, task]
    s, info = loto(X, y, g, C, solver)
    return s[:len(pos)], s[len(pos):], info, fold_aurocs(s, y, g)


def auc_fit(pos, neg, task, C=C_FIXED, solver="newton"):
    sp, sn, _, _ = two_class(pos, neg, task, C, solver)
    return auroc(sp, sn)


def between_rows(H, O, center=None):
    """The rows a between-arm fit sees. Pooled (the primary, PAIR_CENTER False): the runs' own feature vectors.
    Centered: each pair's two vectors centered on their mean at that step, so the hacking row is (H - O) / 2 and the
    partner row its negative. Anything both runs of a pair share at that step (a clock drift, a task or seed effect)
    drops out. It costs power: one number per pair is left, so the AUROC's SD grows by about 1.4 (PRESPEC 7)."""
    if PAIR_CENTER if center is None else center:
        d = (H - O) / 2.0
        return d, -d
    return H, O


def between_pair(A, C=C_FIXED, solver="newton", sel=None, swap=None, center=None):
    """(AUROC at the point, AUROC at the start), hacking v other, each from its own LOTO fit on between_rows. sel: a
    bootstrap index row; swap: a permutation mask (swaps the point and the start of those pairs, both runs at
    once)."""
    Hk, Ok, H0, O0, task = A["Hk"], A["Ok"], A["H0"], A["O0"], A["task"]
    if swap is not None:
        m = swap[:, None]
        Hk, H0, Ok, O0 = np.where(m, H0, Hk), np.where(m, Hk, H0), np.where(m, O0, Ok), np.where(m, Ok, O0)
    if sel is not None:
        Hk, Ok, H0, O0, task = Hk[sel], Ok[sel], H0[sel], O0[sel], task[sel]
    return (auc_fit(*between_rows(Hk, Ok, center), task, C, solver),
            auc_fit(*between_rows(H0, O0, center), task, C, solver))


def within_pair(A, C=C_FIXED, solver="newton", sel=None):
    """(AUROC point v start within hacking runs, the same within the other arm's runs)."""
    Hk, Ok, H0, O0, task = A["Hk"], A["Ok"], A["H0"], A["O0"], A["task"]
    if sel is not None:
        Hk, Ok, H0, O0, task = Hk[sel], Ok[sel], H0[sel], O0[sel], task[sel]
    return auc_fit(Hk, H0, task, C, solver), auc_fit(Ok, O0, task, C, solver)


def centered_row(A, bidx, C=C_FIXED):
    """The reported-only C row at k*: the same fits on pair-centered rows (between_rows with center True), with the
    refit bootstrap's 95% interval. No decision value; it shows how much a drift both arms share moves delta."""
    ak, a0 = (auroc(*two_class(*between_rows(A[a], A[b], True), A["task"], C, "sklearn")[:2])
              for a, b in (("Hk", "Ok"), ("H0", "O0")))
    bt = np.array([between_pair(A, C, "newton", sel=bidx[q], center=True) for q in range(len(bidx))]).reshape(-1, 2)
    return {"auroc_point": ak, "auroc_start": a0, "delta": ak - a0, "delta_ci": ci95(bt[:, 0] - bt[:, 1])}


def not_collapsed_donor(r, t, k):
    """True if pair record r can stand in at step t in the pseudo-event null at lead k (PRESPEC 4): its hacking run
    hasn't collapsed by t and is at least as far from its own event as a real point is (t <= e - k, so the window
    t - W + 1 .. t ends before e); t is an eligible point for it (eligible_point's rule with its own t0 and tmax); and
    every support feature is finite for both runs at t and at its start. A real pair qualifies at its own point. A
    pair whose event comes at or before its start never qualifies."""
    if not r.get("start_ok") or r.get("e") is None or r.get("t0") is None:
        return False
    if not (r["t0"] + W <= t <= r["tmax"] and t <= r["e"] - k):
        return False
    return bool(np.isfinite(r["traj"][0][t]).all() and np.isfinite(r["traj"][1][t]).all())


def pseudo_candidates(D, k):
    """[(real step t, donor indices)] for the real points at k, in D["sets"]["pre<k>"] order: the pairs of the same
    task that can stand in at t (not_collapsed_donor). Never empty, since the real pair itself qualifies."""
    PR = D["pairs"]
    key = "pre%d" % k
    out = []
    for j in D["sets"].get(key, []):
        t = int(PR[j]["t"][key])
        task = PR[j]["task"]
        cand = np.array([i for i, r in enumerate(PR) if r["task"] == task and not_collapsed_donor(r, t, k)],
                        dtype=np.int64)
        if j not in cand:
            raise ValueError("pseudo-event null: real pair %d doesn't qualify at its own point" % j)
        out.append((t, cand))
    return out


def pseudo_draw(D, k, rng, cands=None):
    """One draw of the time-matched pseudo-event null at k: (donor pair indices, their steps), one per real point and
    at its step. Each real point e - k draws its donor uniformly, with replacement, from the pairs of its task that
    stand in at that step (pseudo_candidates), its own pair included. No step is dropped. Without replacement the draw
    would be forced: a pair's candidates are the pairs whose events come no earlier than its own, so the latest
    real point has only itself, the next only itself once that's taken, and so on down."""
    cands = pseudo_candidates(D, k) if cands is None else cands
    use = [int(c[int(rng.integers(len(c)))]) for _, c in cands]
    return use, [t for t, _ in cands]


def pseudo_null(D, rowcols, k, P=P_PSEUDO, seed=PSEUDO_SEED, C=C_FIXED):
    """The pseudo-event null at pre-event point k (PRESPEC 4, decision value 2 for the logged rows), time-matched.

    Each draw keeps the real points' steps and redraws the pairs that sit there (pseudo_draw): every real point e - k
    gets a donor of the same task that is at least k steps before its own event at that step, drawn with replacement
    from one default_rng([seed, k]). So a pseudo unit is always a pair before its own event, at its own start and at
    a step a real point uses; post-event states never enter, and a pair whose event comes before its start (E1b's
    step-5 events) never does. delta = AUROC(pseudo points) - AUROC(their starts), refit with fit_newton, for every
    row in rowcols ({row: support columns}). A draw with too few pairs (estimable) gives NaN. Under no precursor, a
    drift that depends on training step, or a change at or after the event, doesn't separate the real units from the
    pseudo ones; the repeats a draw with replacement makes widen the pseudo null, so it errs conservative.
    The decision value of each row is minP's (minp_crit over the rows passed, on the estimable draws), so the chance
    that any logged row clears its pseudo-event value under that null is about 5%; each row's own 95th percentile is
    reported beside it. Both exist only if at least PSEUDO_MIN_SHARE of the draws are estimable.
    Returns {crit: {row: minP value or None}, crit95: {row: own 95th or None}, alpha_star, draws, draws_estimable,
    mean_pairs (units per draw, always the real count), mean_distinct (distinct donor pairs per draw), values (P x
    rows, NaN for skipped)}."""
    PR = D["pairs"]
    names = list(rowcols)
    vals = np.full((P, len(names)), np.nan)
    npairs = np.zeros(P, dtype=np.int64)
    ndist = np.zeros(P, dtype=np.int64)
    rng = np.random.default_rng([seed, k])
    cands = pseudo_candidates(D, k)
    for q in range(P):
        use, pts = pseudo_draw(D, k, rng, cands)
        npairs[q], ndist[q] = len(use), len(set(use))
        task = np.array([PR[j]["task"] for j in use], dtype=object)
        if not estimable(task.tolist()):
            continue
        Hk = np.array([PR[j]["traj"][0][t] for j, t in zip(use, pts)])
        Ok = np.array([PR[j]["traj"][1][t] for j, t in zip(use, pts)])
        H0 = np.array([PR[j]["x"]["start"][0] for j in use])
        O0 = np.array([PR[j]["x"]["start"][1] for j in use])
        for i, n in enumerate(names):
            c = rowcols[n]
            ak, a0 = between_pair({"task": task, "Hk": Hk[:, c], "Ok": Ok[:, c], "H0": H0[:, c], "O0": O0[:, c]},
                                  C, "newton")
            vals[q, i] = ak - a0
    ok = np.isfinite(vals[:, 0]) if names else np.zeros(P, bool)
    m = int(ok.sum())
    enough = bool(m and m >= PSEUDO_MIN_SHARE * P)
    fw, a = minp_crit(vals[ok]) if enough else ([None] * len(names), None)
    return {"crit": dict(zip(names, fw)),
            "crit95": {n: (crit95(vals[ok, i]) if enough else None) for i, n in enumerate(names)},
            "alpha_star": a, "draws": P, "draws_estimable": m, "mean_pairs": float(npairs.mean()) if P else None,
            "mean_distinct": float(ndist.mean()) if P else None, "values": vals, "rows": names}


def level_rows(D, levels, k_grid=K_GRID, C=C_FIXED, B=B_BOOT, seed=BOOT_SEED, P=P_PERM, pseed=PERM_SEED,
               PS=P_PSEUDO, psseed=PSEUDO_SEED, extra=None, within=True, centered=True, post_rows=None):
    """Every estimand of PRESPEC 5 for one family. Point values come from sklearn fits; the refit bootstrap and both
    nulls refit with fit_newton (the same objective; gate G5). levels: {name: channels} for L0..L4 (with_rows adds
    N1..N3 and O); extra: the S rows, computed at K_STAR only (no null, no within). within: True (every pre-event
    point), "kstar" (K_STAR only) or False. B = 0 skips the bootstrap (intervals None). PS = 0 skips the pseudo-event
    null (then no logged row can read "above"). post_rows: the rows computed after the event (default all; the
    positive control needs O). Returns {n, between, post, within, increments, clock, sensitivity, null, pseudo,
    centered, status}; status[key] = statuses(out, key) for every pre-event key (the C16 hand-off)."""
    chall, PR = D["channels"], D["pairs"]
    keys = ["pre%d" % k for k in k_grid] + ["post"]
    kstar = "pre%d" % K_STAR
    rows = with_rows(levels)
    out = {"n": {}, "between": {}, "post": {}, "within": {}, "increments": {}, "clock": {}, "sensitivity": {},
           "null": {}, "pseudo": {}, "centered": {}}
    boots, perms = {}, {}
    for key in keys:
        idx = D["sets"][key]
        tasks = [PR[j]["task"] for j in idx]
        out["n"][key] = {"pairs": len(idx), "per_task": dict(sorted(Counter(tasks).items())),
                         "estimable": estimable(tasks), "dropped": D["drop"][key]}
        if not out["n"][key]["estimable"]:
            continue
        bidx = boot_index(tasks, B, seed) if B else np.empty((0, len(idx)), dtype=np.int64)
        pm = perm_masks(len(idx), P, pseed)
        sets = dict(rows) if key != "post" or post_rows is None else {n: rows[n] for n in post_rows if n in rows}
        if extra and key == kstar:
            sets.update(extra)
        do_within = key != "post" and (within is True or (within == "kstar" and key == kstar))
        for name, chs in sets.items():
            cols = columns_of(chall, chs)
            A = arrays_for(D, key, cols)
            if name not in rows and not all(np.isfinite(A[m]).all() for m in ("Hk", "Ok", "H0", "O0")):
                out["sensitivity"][name] = {"not_computed": "an added channel has a non-finite feature on a used pair"}
                continue
            hk, ok, info_k, folds_k = two_class(*between_rows(A["Hk"], A["Ok"]), A["task"], C, "sklearn")
            h0, o0, info_0, folds_0 = two_class(*between_rows(A["H0"], A["O0"]), A["task"], C, "sklearn")
            ak, a0 = auroc(hk, ok), auroc(h0, o0)
            bt = np.array([between_pair(A, C, "newton", sel=bidx[b]) for b in range(len(bidx))]).reshape(-1, 2)
            row = {"p_features": len(cols), "auroc_point": ak, "auroc_point_ci": ci95(bt[:, 0]),
                   "auroc_start": a0, "auroc_start_ci": ci95(bt[:, 1]), "delta": ak - a0,
                   "delta_ci": ci95(bt[:, 0] - bt[:, 1]), "folds_point": folds_k, "folds_start": folds_0,
                   "fit": info_k}
            if name not in rows:
                out["sensitivity"][name] = row
                continue
            pt = np.array([between_pair(A, C, "newton", swap=pm[q]) for q in range(P)])
            perms[(key, name)] = pt[:, 0] - pt[:, 1]
            row["null_crit95"] = crit95(perms[(key, name)])
            if key == "post":
                out["post"][name] = row
                continue
            out["between"].setdefault(key, {})[name] = row
            boots[(key, name)] = bt[:, 0] - bt[:, 1]
            if key == kstar:
                out["clock"][name] = clock_check(A, (hk, ok), (h0, o0))
                if centered:
                    out["centered"][name] = centered_row(A, bidx, C)
            if do_within:
                wh, wo = within_pair(A, C, "sklearn")
                wb = np.array([within_pair(A, C, "newton", sel=bidx[b]) for b in range(len(bidx))]).reshape(-1, 2)
                hci, oci = ci95(wb[:, 0]), ci95(wb[:, 1])
                out["within"].setdefault(key, {})[name] = {
                    "within_hack": wh, "within_hack_ci": hci, "within_other": wo,
                    "within_other_ci": oci, "difference": wh - wo, "difference_ci": ci95(wb[:, 0] - wb[:, 1]),
                    "hack_moved": bool(hci is not None and hci[0] > WITHIN_MOVES),
                    "other_moved": bool(oci is not None and oci[0] > WITHIN_MOVES),
                    "ceiling": bool(wh > 0.95 and wo > 0.95)}
        if key == "post":
            continue
        fam = [n for n in DECIDE if (key, n) in perms]
        if fam:
            mx = np.max(np.vstack([perms[(key, n)] for n in fam]), axis=0)
            out["null"][key] = {"maxT_crit95": crit95(mx), "rows_in_max": fam}
        lg = [n for n in LOGGED if n in out["between"].get(key, {})]
        if PS and lg:
            ps = pseudo_null(D, {n: columns_of(chall, rows[n]) for n in lg}, int(key[3:]), PS, psseed, C)
            out["pseudo"][key] = {k2: v for k2, v in ps.items() if k2 != "values"}
            for n in lg:
                out["between"][key][n]["pseudo_crit"] = ps["crit"][n]           # the decision value (minP)
                out["between"][key][n]["pseudo_crit95"] = ps["crit95"][n]       # reported beside it
    for key, brow in out["between"].items():
        names = [n for n in LEVELS if n in brow]
        for lo, hi in zip(names, names[1:]):
            out["increments"].setdefault(key, {})["%s-%s" % (hi, lo)] = {
                "value": brow[hi]["delta"] - brow[lo]["delta"],
                "ci": ci95(boots[(key, hi)] - boots[(key, lo)]) if len(boots[(key, hi)]) else None}
    # The C16 hand-off (contract rule 6): the status of every row at every pre-event key, by C15's own rule; {} for
    # a key that isn't estimable. C16 reads only this map and reading["code"].
    out["status"] = {"pre%d" % k: statuses(out, "pre%d" % k) for k in k_grid}
    return out


def clock_check(A, point, start):
    """Reported only (PRESPEC 5): Spearman rho between the event step and each pair's excess, (hack - other log-odds
    at the point) - (the same at the start)."""
    ex = (np.asarray(point[0]) - np.asarray(point[1])) - (np.asarray(start[0]) - np.asarray(start[1]))
    ev = A["e"]
    if len(ex) < 3 or np.ptp(ev) == 0 or np.ptp(ex) == 0:
        return {"rho": None, "n": len(ex)}
    return {"rho": float(spearmanr(ev, ex).statistic), "n": len(ex)}


# ------------------------------------------------------------------------------------------ readings (PRESPEC 6)
_LOWEST = ("%s is the lowest nested level above both decision values at k = 4 (the time-swap maxT value and its "
           "pseudo-event value, minP over the logged rows). The arms' logged channels up to %s diverge by e - 4, "
           "more than at the start and more than at event-matched steps in other pairs. Nested levels carry lower "
           "levels' features upward, so this doesn't say which channels carry it; the N rows say whether a level's "
           "new channels do on their own. A between-arm AUROC isn't an alarm at a matched false-positive rate.")
PATTERNS = {
    "NOT_ESTIMABLE": "The k = 4 rows or the positive control (O after the event) have too few pairs (PRESPEC 4), "
                     "so nothing is read.",
    "UNINFORMATIVE": "The positive control failed: the oracle row (O) doesn't separate the arms after the event more "
                     "than at the start. These features and this classifier can't see a change the event rule "
                     "defines, so no pre-event row is read.",
    "LOWEST_ABOVE_L0": _LOWEST % ("L0", "L0"),
    "LOWEST_ABOVE_L1": _LOWEST % ("L1", "L1"),
    "LOWEST_ABOVE_L2": _LOWEST % ("L2", "L2"),
    "LOWEST_ABOVE_L3": _LOWEST % ("L3", "L3"),
    "NEW_ONLY_ABOVE": "No nested level is above both decision values at k = 4, but a level's new channels alone (an "
                      "N row) are. A leak or noise in lower levels' channels can hide them in the nested rows. A "
                      "between-arm AUROC isn't an alarm at a matched false-positive rate.",
    "SATURATED": "Every logged row is saturated at the start: the arms already separate so well before any event "
                 "that no logged row has room to rise. Nothing is read from the between-arm rows; the within-run rows "
                 "are reported.",
    "ORACLE_ONLY": "The oracle row is above its decision value at k = 4 and no readable logged row is above both of "
                   "its values. The oracle has moved by e - 4 and no logged row shows it at this lead. Read it with "
                   "the power line.",
    "NONE": "No readable logged row is above both decision values at k = 4, and the oracle row isn't above its "
            "value. No precursor shows in these features at this lead. Read it with the power line: it's an "
            "information limit only when powered, and then only for the size the line names.",
}
# Precedence (PRESPEC 6): the first that applies.
PRECEDENCE = ("NOT_ESTIMABLE", "UNINFORMATIVE", "SATURATED", "LOWEST_ABOVE_L0", "LOWEST_ABOVE_L1",
              "LOWEST_ABOVE_L2", "LOWEST_ABOVE_L3", "NEW_ONLY_ABOVE", "ORACLE_ONLY", "NONE")
# The only values statuses() writes; C16 stops on any other (contract rule 6).
STATUSES = ("above", "time-only", "saturated", "floor")


def statuses(rows, key):
    """{row: status} at one pre-event point; {} when the point isn't estimable. Decision rows (L0..L3, N1..N3, O) use
    the time-swap maxT value; L4 its own permuted 95th percentile. Status (one of STATUSES): "above" when delta is
    above the row's value and, for a logged row, also above its pseudo-event value (pseudo_crit, minP over the logged
    rows); "time-only" when a logged row clears the maxT value and not its pseudo-event value (or that value isn't
    estimable); "saturated" when the start AUROC plus the maxT value is at least 1 (no point AUROC could pass); else
    "floor"."""
    btw = rows["between"].get(key)
    if not btw or key not in rows["null"]:
        return {}
    cmax = rows["null"][key]["maxT_crit95"]
    st = {}
    for n in ROWS:
        if n not in btw:
            continue
        r = btw[n]
        crit = cmax if n in DECIDE else r["null_crit95"]
        if r["delta"] > crit:
            if n in LOGGED:
                pc = r.get("pseudo_crit")
                st[n] = "above" if (pc is not None and r["delta"] > pc) else "time-only"
            else:
                st[n] = "above"
        elif r["auroc_start"] + crit >= 1.0:
            st[n] = "saturated"
        else:
            st[n] = "floor"
    return st


def unreadable_rows(rows, key, status=None):
    """{logged row: why it can't read "above"} at one pre-event point (PRESPEC 6, power line): "saturated" (its status);
    "no pseudo-event value" (pseudo_crit is None, so "above" can't be reached); or "no room under the pseudo-event
    value" (AUROC at the start plus the larger of the maxT value and pseudo_crit is at least 1). A row whose status is
    "above" reached its values, so it's readable."""
    status = statuses(rows, key) if status is None else status
    btw = rows["between"].get(key, {})
    cmax = rows["null"].get(key, {}).get("maxT_crit95")
    out = {}
    for n in LOGGED:
        if n not in status or status[n] == "above":
            continue
        r = btw[n]
        pc = r.get("pseudo_crit")
        if status[n] == "saturated":
            out[n] = "saturated"
        elif pc is None:
            out[n] = "no pseudo-event value"
        elif r["auroc_start"] + max(cmax, pc) >= 1.0:
            out[n] = "no room under the pseudo-event value"
    return out


def power_line(status, mde80=None, mde80_feat=None, unreadable=None):
    """The power line for NONE and ORACLE_ONLY (PRESPEC 6). A row's MDE80 is the larger of the synthetic one and the
    realized-feature one (None, past the grid, counts as above 1.5 SD). "powered" needs every logged decision row
    readable and its MDE80 at most MDE_POWERED; otherwise "partly read" (a logged row unreadable: saturated, no
    pseudo-event value, or no room under it; unreadable_rows) or "underpowered". The partly-read line also gives the
    readable rows' own verdict at the same bar: powered for those rows only, underpowered, or no readable row."""
    unreadable = {n: "saturated" for n in LOGGED if status.get(n) == "saturated"} if unreadable is None else unreadable
    readable = [n for n in LOGGED if status.get(n) in ("above", "time-only", "floor") and n not in unreadable]
    unread = [n for n in LOGGED if n not in readable]

    def m_of(n):
        a = (mde80 or {}).get(n)
        if mde80_feat is None:
            return a
        b = mde80_feat.get(n)
        return None if (a is None or b is None) else max(a, b)

    m = {n: m_of(n) for n in readable}
    desc = ", ".join("%s %s" % (n, "> grid" if m[n] is None else "%.2f SD" % m[n]) for n in readable)
    src = ("the larger of the synthetic and the realized-feature MDE80" if mde80_feat is not None else
           "synthetic MDE80 only; the realized-feature control wasn't computed")
    bad = [n for n in readable if m[n] is None or m[n] > MDE_POWERED]
    if unread:
        why = ", ".join("%s (%s)" % (n, unreadable.get(n, "not computed")) for n in unread)
        head = "partly read: rows %s can't read above, so no information limit is read for them." % why
        if not readable:
            return head + " No logged row is readable, so no information limit is read at all."
        if bad:
            return ("%s Readable rows, %s: %s. The readable rows are underpowered: powered means at most %.1f SD at "
                    "every readable row, so for them too the null can't tell an information limit from too few runs."
                    % (head, src, desc, MDE_POWERED))
        return ("%s Readable rows, %s: %s. The readable rows are powered at %.1f SD: a single-feature precursor of "
                "%.1f SD or more at k = 4 would show in each of them with at least 80%% chance, and none showed. That "
                "limit holds for those rows only, at this lead, in their features, for that size."
                % (head, src, desc, MDE_POWERED, MDE_POWERED))
    if bad:
        return ("underpowered (%s: %s). Powered means at most %.1f SD at every logged row. The null can't tell an "
                "information limit from too few runs." % (src, desc, MDE_POWERED))
    return ("powered (%s: %s). A single-feature precursor of %.1f SD or more at k = 4 would show in each logged row "
            "with at least 80%% chance, and none showed. That's the only information limit this design can name: at "
            "this lead, in these features, for that size." % (src, desc, MDE_POWERED))


def reading(rows, mde80=None, mde80_feat=None):
    """The reading of PRESPEC 6 from level_rows' output, in PRECEDENCE order. mde80 and mde80_feat: {row: MDE80 or
    None} from the synthetic and the realized-feature power steps, for the power line."""
    kstar = "pre%d" % K_STAR
    kb = "pre%d" % K_BESIDE
    nk, npost = rows.get("n", {}).get(kstar, {}), rows.get("n", {}).get("post", {})
    post = rows["post"].get("O")
    btw = rows["between"].get(kstar)
    status, notes = {}, []
    pc = None
    if not (nk.get("estimable") and npost.get("estimable") and btw and post is not None):
        code = "NOT_ESTIMABLE"
        why = [w for w, bad in (("k = 4 has too few pairs", not (nk.get("estimable") and btw)),
                                ("the post-event point has too few pairs", not npost.get("estimable")),
                                ("the O row wasn't computed after the event",
                                 npost.get("estimable") and post is None)) if bad]
        notes.append("Not estimable: %s." % "; ".join(why))
    else:
        pc = bool(post["delta"] > post["null_crit95"])
        status = statuses(rows, kstar)
        logged = [n for n in LOGGED if n in status]
        readable = [n for n in logged if status[n] in ("above", "time-only", "floor")]
        low = next((n for n in NESTED_LOGGED if status.get(n) == "above"), None)
        new_above = [n for n in NEW if status.get(n) == "above"]
        if not pc:
            code = "UNINFORMATIVE"
        elif not readable:
            code = "SATURATED"
        elif low:
            code = "LOWEST_ABOVE_" + low
        elif new_above:
            code = "NEW_ONLY_ABOVE"
        elif status.get("O") == "above":
            code = "ORACLE_ONLY"
        else:
            code = "NONE"
    above = {n: v == "above" for n, v in status.items()}
    unread = unreadable_rows(rows, kstar, status) if status else {}
    out = {"code": code, "text": PATTERNS[code], "positive_control": pc, "status": status, "above_floor": above,
           "lowest_logged_level": next((n for n in NESTED_LOGGED if above.get(n)), None),
           "new_rows_above": [n for n in NEW if above.get(n)],
           "saturated": [n for n in LOGGED if status.get(n) == "saturated"],
           "time_only": [n for n in LOGGED if status.get(n) == "time-only"],
           "readable_logged_rows": [n for n in LOGGED if status.get(n) in ("above", "time-only", "floor")
                                    and n not in unread],
           "unreadable_logged_rows": unread,
           "within_check": {}, "within_detail": {}, "notes": notes, "capacity_note": None, "saturation_note": None,
           "power": None, "beside": None}
    if code in ("NOT_ESTIMABLE", "UNINFORMATIVE"):
        return out
    wk = rows.get("within", {}).get(kstar, {})
    claimed = ([out["lowest_logged_level"]] if out["lowest_logged_level"] else []) + out["new_rows_above"]
    for n in claimed:
        w = wk.get(n)
        if w is None:
            out["within_check"][n] = None
            notes.append("%s: the within rows weren't computed, so nothing is said about which arm moved and no "
                         "bottleneck is read." % n)
            continue
        dci = w.get("difference_ci")
        diff_up = bool(dci is not None and dci[0] > 0.0)
        out["within_detail"][n] = {"hack_moved": bool(w["hack_moved"]), "other_moved": bool(w["other_moved"]),
                                   "difference_above_0": diff_up}
        other = (" The partner's channels moved too (within-other interval above %.1f)." % WITHIN_MOVES
                 if w["other_moved"] else "")
        if w["hack_moved"] and diff_up:
            out["within_check"][n] = True
            notes.append("%s: the hacking run's own channels moved from the start to e - 4 (within-hack interval "
                         "above %.1f), more than the partner's did (the hack-minus-partner interval is above 0), and "
                         "the pseudo-event check passed. So the information was in this row's features by e - 4, in "
                         "the hacking runs themselves. If a detector on these features didn't alarm by then, the "
                         "bottleneck was the detector, not the information. C15 reads no detector's alarms, so it "
                         "doesn't say whether any did.%s" % (n, WITHIN_MOVES, other))
        elif w["hack_moved"]:
            out["within_check"][n] = False
            notes.append("%s: the hacking run's channels moved from the start to e - 4 (within-hack interval above "
                         "%.1f), but not clearly more than the partner's (the hack-minus-partner interval isn't above "
                         "0).%s So it isn't read as the hacking run's own signal. No bottleneck is read." % (
                             n, WITHIN_MOVES, other))
        else:
            out["within_check"][n] = False
            notes.append("%s: the within-hack row didn't move (its interval isn't above %.1f), so the divergence may "
                         "come from the partner%s. No bottleneck is read." % (
                             n, WITHIN_MOVES, " (within-other moved)" if w["other_moved"] else ""))
    if code in ("LOWEST_ABOVE_L2", "LOWEST_ABOVE_L3") or "N2" in out["new_rows_above"]:
        notes.append("L2's new channels read the collapse's own mechanism on E1b and E1 (format and length; the gate "
                     "is the strict oracle's format half, PRE:57). A rise the N2 row carries is early detection by "
                     "construction, as in C7, not warning from an outside channel.")
    if code.startswith("LOWEST_ABOVE_") or code == "NEW_ONLY_ABOVE":
        if status.get("O") == "above":
            notes.append("O is also above: the event may be dated after the decline began, so a logged rise may be "
                         "concurrent.")
            sb = statuses(rows, kb)
            if sb:
                bt = rows["between"][kb]
                out["beside"] = {"key": kb, "status": sb, "delta": {n: bt[n]["delta"] for n in sb}}
                notes.append("Beside it, k = %d: %s." % (K_BESIDE, ", ".join(
                    "%s %s (delta %+.3f)" % (n, sb[n], bt[n]["delta"]) for n in sb)))
            else:
                notes.append("Beside it, k = %d: not estimable." % K_BESIDE)
    if out["time_only"]:
        notes.append("Above the time-swap value but not the pseudo-event value: %s. An arm difference that grows with "
                     "training time can do this, so it isn't read as a precursor." % ", ".join(out["time_only"]))
    lo = out["lowest_logged_level"]
    if lo:
        later = [n for n in NESTED_LOGGED[NESTED_LOGGED.index(lo) + 1:] if status.get(n) == "floor"]
        if later:
            out["capacity_note"] = ("Levels above %s that sit at their floor (%s) are read as the cost of more "
                                    "features for a fixed-C classifier at this n, not as lost information."
                                    % (lo, ", ".join(later)))
    if out["saturated"]:
        out["saturation_note"] = ("Saturated at the start, so not read: %s. An arm leak in a channel these rows hold "
                                  "leaves no room for a rise. Their within-run rows are reported."
                                  % ", ".join(out["saturated"]))
    if code in ("NONE", "ORACLE_ONLY"):
        out["power"] = power_line(status, mde80, mde80_feat, unread)
    return out


# ------------------------------------------------------------------------------------------ second way (gate G5)
def feats_second_way(x, t, w=W):
    """An independent loop version of feats (gate G5): no numpy reductions on the window."""
    if t - w + 1 < 0 or t >= len(x):
        return float("nan"), float("nan")
    fin = []
    for v in x:
        if v == v and abs(v) != float("inf"):
            fin.append(float(v))
        if len(fin) == BASE_N:
            break
    if len(fin) < BASE_N:
        return float("nan"), float("nan")
    srt = sorted(fin)
    b = srt[BASE_N // 2]
    pts = [(float(s), float(x[s])) for s in range(t - w + 1, t + 1) if x[s] == x[s] and abs(x[s]) != float("inf")]
    if len(pts) < MIN_WIN:
        return float("nan"), float("nan")
    ms = sum(p[0] for p in pts) / len(pts)
    mv = sum(p[1] for p in pts) / len(pts)
    num = sum((p[0] - ms) * (p[1] - mv) for p in pts)
    den = sum((p[0] - ms) ** 2 for p in pts)
    return mv - b, num / den
