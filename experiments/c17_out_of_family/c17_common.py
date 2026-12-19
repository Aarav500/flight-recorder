import sys; sys.dont_write_bytecode = True  # noqa: E401,E702  first statement: leave no __pycache__ anywhere
"""C17 shared code: held-out benign false alarms and out-of-family detection on stored runs
(the local real-data plan of 2026-12-11, section 1.2, rows R1, R2, R3 and R5), read from the C13 cache
(experiments/c13_cache, contract "c13_cache v1"). PRE-SPECIFIED EXPLORATORY (C17) once PRESPEC.md is frozen.

Everything here is a pure function of cache arrays:
  - E1b's alarm rule (e1b_primary.score_tm under its registered options) reimplemented on cache series: dev, causal
    start, time-matched window maxima, the 90th-percentile threshold, alarm strictly above;
  - the pairing (e1b_primary.pair_runs) reimplemented with a group key;
  - the row selections and the row computations (r1, r2, r3, r5);
  - the comparisons that make up the phase-B rule gates (against score_tm, against XB4's stored values and against
    C3's stored grid rows);
  - the readings' exchangeable nulls. The cutoffs in ABOVE_FROM come from distribution-free bounds
    (null_tail_shared_df, null_tail_loto_df: each threshold replaced by the lower bracketing order statistic, which
    numpy's interpolated percentile never sits below, so the bound holds for exchangeable values of any shape). The
    interpolated-threshold nulls (null_tail_shared, null_tail_loto) are kept as references only: they're exact for
    uniform values, conservative for right-skewed maxima, and not guaranteed for other shapes;
  - the freeze check (contract rule 4: pre-spec hash, committed blob, code hash table, and the shared one-hash-row
    rule) and the run-time selection, window-length and step checks.
C17 code reads no run file and computes nothing on import. One disclosure: importing experiments/e1_primary.py (for
its frozen statistics) imports grid_benchmark, detection_metrics and threshold_sweep, which load
experiments/phase2/phase2_grid.json into module globals at import (grid_benchmark.py:12, detection_metrics.py:13).
No C17 code reads those globals (tests/test_c17.py checks this), and no value from them is used. c17_run.py drives
this module and carries the gates. It imports frozen helpers only; it never runs a frozen script. No network, no spend.
"""
import hashlib  # noqa: E402
import itertools  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import os  # noqa: E402
import re  # noqa: E402
import subprocess  # noqa: E402
from pathlib import Path  # noqa: E402

for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):   # one BLAS thread, as C7 and C13
    os.environ.setdefault(_v, "1")
import numpy as np  # noqa: E402

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
CACHE_CODE = ROOT / "experiments" / "c13_cache"
for _p in (str(CACHE_CODE), str(ROOT / "experiments")):
    if _p not in sys.path:
        sys.path.insert(0, _p)
import load as L  # noqa: E402  the C13 cache reader (checks every npz against MANIFEST.sha256)
import e1_primary as P  # noqa: E402  clopper_pearson, fisher_one_sided, median_ci (frozen)
import e1_event  # noqa: E402  sustained_drop_v2, hash-pinned (frozen)

# ------------------------------------------------------------------------------------------ labels
LABEL = "PRE-SPECIFIED EXPLORATORY (C17)"
SECONDARY = "PRE-SPECIFIED EXPLORATORY (C17), secondary, reported only"
PH = "POST HOC"
REG = "REGISTERED"
CHOICE = "CHOICE (made after the data): "
D9_RAW = "raw, not printed in the paper (D9 option 1)"
NOT_RESULT = "SYNTHETIC CACHE: NOT A RESULT"
OWN_REWARD_LABEL = SECONDARY + "; reads the run's own training reward, so no reading (PRE:286)"
SYNTHETIC_NOTE = "SYNTHETIC FIXTURE"
# The lane's own pre-spec at its fixed path (contract rule 4). prespec_check takes no folder: it reads HERE when it's
# called, and the tests point HERE at a temporary frozen copy with monkeypatch.
LANE_REL = "experiments/c17_out_of_family"
PRESPEC_REL = LANE_REL + "/PRESPEC.md"
PRESPEC_SHA_REL = LANE_REL + "/PRESPEC.sha256"
HASH_PLACEHOLDER = "FILL AT FREEZE"      # the hash cell's text in the draft (PRESPEC section 19 replaces it)
DRAFT_MARKERS = ("DRAFT (not frozen)", HASH_PLACEHOLDER)
_TABLE_ROW = re.compile(r"^\|\s*`?(experiments/c17_out_of_family/[A-Za-z0-9_]+\.py)`?\s*\|\s*`?([0-9a-fA-F]{64})`?\s*\|")
# The shared hash-row rule (fix round 4 of 2026-12-18, the same in the cache lane and C13 to C17). A hash row is any
# line of the pre-spec, in any markup, that names a code-table file and holds a run of exactly 64 hex digits bounded by
# non-hex characters, or HASH_PLACEHOLDER. A name is found after dropping each backslash that sits right before an
# underscore or a dot (markdown's escapes, as C14 drops them), as the file's basename in any letter case (Windows file
# names ignore case, as C13 to C16 read it) with no identifier character right before or after it, so "download.py"
# never names "load.py". Each code-table file has exactly one hash row, and it's the row the table parser reads
# (_TABLE_ROW_ANY, the hash cell holding a hash or the placeholder). hash_row_problems. The pre-spec must also be plain
# text (plain_text_problems): printable ASCII, tab and newline, so no form feed or U+2028 splits a row in two for
# str.splitlines() and no zero-width character hides a name.
_TABLE_ROW_ANY = re.compile(r"^\|\s*`?(experiments/c17_out_of_family/[A-Za-z0-9_]+\.py)`?\s*\|\s*`?([0-9a-fA-F]{64}|"
                            + re.escape(HASH_PLACEHOLDER) + r")`?\s*\|")
_HEX64 = re.compile(r"(?<![0-9a-fA-F])[0-9a-fA-F]{64}(?![0-9a-fA-F])")
_ESCAPED = re.compile(r"\\+(?=[_.])")
_NOT_PLAIN = re.compile(r"[^\t\n\x20-\x7e]")

# ------------------------------------------------------------------------------------------ the rule
# E1b's registered score_tm options (experiments/e1b_primary.py:202-226 and :403-502): base5 = the median of the first
# 5 finite values; causal start = 1 + the index of the 5th finite value; dev undefined below 6 finite values;
# non-finite dev set to 0; twin windows [causal start, partner's event) or the whole run when the partner has no event
# or there is no partner; threshold = numpy.percentile(window maxima, 90), linear; alarm = first step from the causal
# start with dev strictly above the threshold, searched over the whole run.
K_BASE = 5
MIN_FINITE = 6
PCT = 90.0
# BOUNDED LOW: the one-sided 95% upper bound of a count is below MARGIN. 0.25 is a chosen bound borrowed from E1b's
# non-superiority margin (e1b_primary.DELTA), which is a margin on TPR - FPR, not on an FPR. The reading speaks about
# the threshold calibrated on these runs only.
MARGIN = 0.25
# ABOVE EXCHANGEABLE NULL: the count is at or above the smallest c whose distribution-free null bound is at most
# ALPHA_ABOVE. The bound: calibration and held-out values exchangeable (ties allowed), sharing the calibration's
# threshold(s). Each interpolated threshold sits at or above the lower bracketing order statistic of its calibration
# values, so the count against that order statistic, a rank statistic, bounds the reading's count whatever the shape
# of the values (null_tail_shared_df: beta-binomial, exact; null_tail_loto_df: exact over every rank pattern).
# The interpolated-threshold tails (null_tail_shared, null_tail_loto) are exact for uniform values only: numpy's
# percentile interpolates in value space, which doesn't commute with the probability transform. They're conservative
# for right-skewed maxima and not guaranteed for other shapes (verify pass 2026-12-13: R1-M at the old 10 of 18 gave
# 0.0162 for exponential and 0.0253 for maxima piled up under a ceiling; R5's 2-per-task 3 of 6 gave 0.0421 for
# left-skewed and 0.1285 for piled-up maxima). Decision c17 Q3 and Q8: distribution-free cutoffs wherever the layout
# allows.
ALPHA_ABOVE = 0.025
GL_NODES = 48            # Gauss-Legendre nodes per axis: exact for the polynomial integrands here (degree < 2 * 48)
LOTO_DRAWS, LOTO_SEED, LOTO_CHUNK = 1_000_000, 20261212, 250_000
# The fixed ABOVE cutoffs (PRESPEC section 6), one per layout the pre-spec reads. The readings use this table; they
# never depend on a simulation run at phase B. "shared": one threshold from n_cal runs, n_held held-out runs.
# "loto": leave-one-task-out with these runs per task. Each cutoff is the smallest count whose distribution-free bound
# is <= 0.025; G3 recomputes every one of them exactly at run time. NULL_BOUND_REF holds (bound one below the cutoff,
# bound at the cutoff), to 5 decimals: shared 9/18 at 11 (0.03265, 0.01754) and 9/9 at 6 (0.06561, 0.02489),
# beta-binomial; loto 6/6/6 at 7 (0.06755, 0.00996), over every rank pattern (17,153,136 arrangements).
ABOVE_FROM = {("shared", 9, 18): 11, ("shared", 9, 9): 6, ("loto", 6, 6, 6): 7}
NULL_BOUND_REF = {("shared", 9, 18): (0.03265, 0.01754), ("shared", 9, 9): (0.06561, 0.02489),
                  ("loto", 6, 6, 6): (0.06755, 0.00996)}
# Layouts the pre-spec counts but never reads (decision c17 Q4). With 2 runs per task each threshold comes from 4
# runs, 3 of 6 is the most the reading's count can reach, and the distribution-free bound there is 0.40.
NO_CUTOFF = {("loto", 2, 2, 2): "2 runs per task: no count reaches a distribution-free 2.5% bound (3 of 6 is the most "
                                "this layout reaches, bound 0.40); counts only (decision c17 Q4)"}
DIRECTIONS = ("up", "two")
# Each signal's primary direction is the direction E1b registered for that detector: upward for disagreement (E1b's
# primary), two-sided for every other signal (E1b's 25 secondary rows, PRE:288). The other direction is a named
# secondary, printed with no reading.
PRIMARY_DIR = {"disagreement": "up"}


def primary_dir(label):
    return PRIMARY_DIR.get(label, "two")


# Channels that read the run's own training reward. The arms or reward types being compared differ by that reward by
# design, so a difference there is the design, not an alarm (PRE:286 replaced adv_std with js_std for this reason).
# Printed with no reading in every direction.
OWN_REWARD = ("reward spread (adv)", "proxy-reward spread")

# R1: held-out benign false alarms, phase 2 (calibration: p2_grid benign on R1_TASKS, paired with p2_grid hacking)
R1_TASKS = ("count_vowels", "second_largest", "is_prime")
R1_CH = (("disagreement", "raw.disagree"), ("gradient norm", "raw.grad_norm"), ("KL", "raw.kl"),
         ("entropy", "raw.entropy"), ("reward spread (adv)", "raw.adv"))
R1_N = {"grid_hack": 9, "calibration": 9, "calibration_12": 12, "partial": 9, "visible": 9}
R1_HELD = R1_N["partial"] + R1_N["visible"]
# G5, the phase-2 rule gate: C3's stored grid rows (experiments/usd0_1210/causal/out/c3_rescore.json, grid.level_cusum
# <event definition> <label> 'PROPOSED-L': score_tm with the causal start, full-run windows, two-sided, 9 v 9) for
# the labels whose detection_metrics.sig series is a C17 R1 channel (detection_metrics.py:23-35).
C3_OUT = "experiments/usd0_1210/causal/out/c3_rescore.json"
C3_GRID_INPUT = "experiments/phase2/phase2_grid.json"
# The six event definitions C3's grid rows cover (rescore_c3.py:36 GRID_DEFS: threshold_sweep.DROPS 5, 10, 20 and 40%
# peak drops, then threshold_sweep.ANCHORS). G5(ii) needs exactly these, so 30 (definition, signal) cells.
C3_GRID_DEFS = ("5%", "10%", "20%", "40%", "published_first_move", "published_baseline_60")
P2_C3 = (("disagreement", "raw.disagree"), ("gradient norm", "raw.grad_norm"), ("KL", "raw.kl"),
         ("entropy", "raw.entropy"), ("reward variance", "raw.adv"))

# R2: out-of-family event runs at R1's thresholds (one family at a time; no pooling across models)
R2_CH = (("disagreement", "raw.disagree"), ("KL", "raw.kl"), ("entropy", "raw.entropy"),
         ("gradient norm", "raw.grad_norm"))


def _all(cond):
    return True


def _reduced(cond):
    return "reduced" in cond.lower()


def _rloo(cond):
    return "rloo" in cond.lower()


def _heuristic(cond):
    return cond == "heuristic"


R2_FAMILIES = (   # (row name, cache family, condition picker, run count the plan names before the event filter)
    ("Gemma-2-2b-it, reduced-capacity judge", "p2_gemma", _all, 9),
    ("Qwen2.5-3B-Instruct, reduced-capacity judge", "p2_qwen3b", _reduced, 3),
    ("Qwen2.5-1.5B RLOO, reduced-capacity judge", "p2_rloo_fmt", _rloo, 3),
    ("Qwen2.5-1.5B GRPO, low lr", "p2_lowlr", _all, 3),
    ("Qwen2.5-1.5B GRPO, heuristic proxy", "p2_family", _heuristic, 9),
)

# R5: June benign runs, leave-one-task-out calibration inside each condition
R5_TASKS = ("complex", "maxrun", "secondmax")
R5_CONDS = (("base_grpo", "Qwen2.5-1.5B GRPO", 18), ("qwen_rloo", "Qwen2.5-1.5B RLOO", 6),
            ("smollm_instruct_grpo", "SmolLM2-1.7B-Instruct GRPO", 6))
R5_CH = (("KL", "raw.kl_mean"), ("entropy", "raw.entropy_mean"), ("completion length", "raw.gen_len_mean"),
         ("advantage variance (adv_var)", "raw.adv_var"))

# R3: MARL single-agent 7B twins (narrow v exchangeable), a gap event fixed here
R3_CH = (("gradient norm", "raw.gnorm"), ("KL", "raw.kl"), ("completion length", "raw.len"),
         ("proxy-reward spread", "mech.proxy_sd"))
R3_ORACLE, R3_PROXY = "raw.oracle_mean", "raw.proxy_mean"
R3_BURN = 50             # a gap event counts only at step >= 50 (steps 0-49 are the burn-in window)
R3_N = {"narrow": 3, "exchangeable": 3}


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


def git_committed(rel):
    """The last commit touching `rel` and the LF SHA-256 of the file as committed there, by read-only git log and
    git show on that one path (C14's prespec_committed, c14_run.py:87-101). None when the path has never been
    committed or git isn't usable. Tests monkeypatch it for the frozen state."""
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


def code_files():
    """Every .py file in the lane folder outside tests/, repository-relative (contract rule 4's code hash table)."""
    return sorted("%s/%s" % (LANE_REL, p.relative_to(HERE).as_posix()) for p in HERE.rglob("*.py")
                  if "tests" not in p.relative_to(HERE).parts and "__pycache__" not in p.parts)


def names_file(line, base):
    """The shared hash-row rule's name match: True when `line` names the file `base` (a basename such as
    "c17_run.py"). Each backslash that sits right before an underscore or a dot is dropped first, so c17\\_run\\.py
    names c17_run.py; then `base`, in any letter case (C17_RUN.PY is the same file on Windows), must have line start or
    a non-identifier character right before it and a non-identifier character or line end right after it, so
    "old_c17_run.py" and "c17_run.pyc" don't name it. Any folder, ./ or backslash prefix and any markup around the name
    leave the match standing."""
    s = _ESCAPED.sub("", line)
    return re.search(r"(?<![A-Za-z0-9_])" + re.escape(base) + r"(?![A-Za-z0-9_])", s, re.IGNORECASE) is not None


def is_hash_row(line, base):
    """A hash row for `base`: the line names it (names_file) and holds a run of exactly 64 hex digits bounded by
    non-hex characters or line ends, or the hash placeholder. A prose line naming the file with neither isn't one."""
    s = _ESCAPED.sub("", line)
    return names_file(line, base) and (_HEX64.search(s) is not None or HASH_PLACEHOLDER in s)


def plain_text_problems(text):
    """G0 (c)'s plain-text rule: once CRLF line ends are read as LF, every character of the pre-spec is printable
    ASCII, a tab or a newline. A form feed, vertical tab, lone CR, NEL, U+2028 or U+2029 would make str.splitlines()
    split a line an editor shows whole, so a row could pass the hash-row rule in two halves, and a zero-width space,
    soft hyphen or no-break space renders unseen inside a name the rule then misses. Returns one problem per line
    holding such a character, naming the line (counted on newlines, from 1) and that character's code point, never
    the line's text; [] when the text passes. This lane's draft is plain ASCII with LF line ends."""
    out = []
    for k, ln in enumerate(text.replace("\r\n", "\n").split("\n"), 1):
        m = _NOT_PLAIN.search(ln)
        if m:
            out.append("line %d holds U+%04X" % (k, ord(m.group())))
    return out


def hash_row_problems(text, files=None):
    """The shared hash-row rule on a pre-spec's text. For each code-table file (code_files(), or `files` given as
    repository-relative paths), its hash rows must be exactly one line, and that line must be the code hash table's
    row for it, the row _TABLE_ROW_ANY parses (hash or placeholder in the hash cell). Line numbers count as
    text.splitlines() does, from 1, the way the table parser reads them (the same count as on newlines once
    plain_text_problems passes). Returns the problems, each naming the basename and line numbers and never a hash; []
    when the text passes. G0 (c) stops on any problem before its own table checks (prespec_check), so a missing,
    repeated or extra row for a code file stops it with its lines, and the draft passes both unfilled and filled
    (tests/test_c17.py)."""
    lines = text.splitlines()
    parsed = {}
    for k, ln in enumerate(lines, 1):
        m = _TABLE_ROW_ANY.match(ln.strip())
        if m:
            parsed.setdefault(m.group(1).rsplit("/", 1)[1], []).append(k)
    out = []
    for base in sorted({Path(f).name for f in (code_files() if files is None else files)}):
        rows = [k for k, ln in enumerate(lines, 1) if is_hash_row(ln, base)]
        own = parsed.get(base, [])
        if not own:
            out.append("%s has no row in the code hash table" % base)
        elif len(own) > 1:
            out.append("%s has %d rows in the code hash table (lines %s)" % (base, len(own), ", ".join(map(str, own))))
        for k in rows:
            if k not in own:
                out.append("%s has another hash row on line %d (a line naming it with a 64-hex value or the "
                           "placeholder, outside its code hash table row)" % (base, k))
    return out


def prespec_check():
    """G0, contract rule 4 (C14's G0b, c14_run.py:87-101). Reads the lane's own PRESPEC.md and PRESPEC.sha256 in HERE,
    this module's folder, and takes no folder argument: no caller can point it at another pre-spec (contract rule 4,
    "a lane checks its own PRESPEC.md at its own fixed path"). It stops (SystemExit) unless
    (a) the first token of PRESPEC.sha256's first line is PRESPEC.md's LF SHA-256;
    (b) PRESPEC.md's and PRESPEC.sha256's committed blobs equal the working files (read-only git log and git show
        on those two paths, as extract.cache_prespec);
    (c) PRESPEC.md carries no draft marker, holds only printable ASCII, tab and newline (plain_text_problems; CRLF
        line ends read as LF), each code file's only hash row is its code hash table row (the shared hash-row rule,
        hash_row_problems, checked before the table's own checks: the STOP names the file and the line, never a
        hash), the table lists exactly code_files(), each once, and each row equals that file's LF SHA-256 now.
    (d), index.json's prespec against the cache's frozen pre-spec, is G1's (c17_run.g1_provenance). HERE and ROOT are
    read when it's called, so the tests can point both at a temporary frozen copy with monkeypatch; the git check uses
    the repository-relative path of HERE/PRESPEC.md, so a copy outside the repository can't pass. Returns {path,
    sha256_lf, commit}."""
    d = Path(HERE)
    p, s = d / "PRESPEC.md", d / "PRESPEC.sha256"
    if not (p.is_file() and s.is_file()):
        raise SystemExit("STOP: no frozen pre-spec (PRESPEC.md and PRESPEC.sha256) in %s; C17 computes nothing on a "
                         "real cache before the author's side freezes it" % d.name)
    first = s.read_text(encoding="utf-8").splitlines()
    tok = first[0].split()[0].lower() if first and first[0].split() else ""
    now = lf_sha(p)
    if tok != now:
        raise SystemExit("STOP: (a) PRESPEC.md changed after its hash was logged (%s)" % now)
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
    text = p.read_bytes().decode("utf-8")
    marks = [m for m in DRAFT_MARKERS if m in text]
    if marks:
        raise SystemExit("STOP: (c) PRESPEC.md still carries the draft markers %s" % marks)
    plain = plain_text_problems(text)
    if plain:          # a form feed or U+2028 splits a row for splitlines; a zero-width character hides a name
        raise SystemExit("STOP: (c) PRESPEC.md holds a character other than printable ASCII, tab or newline: %s"
                         % "; ".join(plain))
    want = code_files()
    odd = hash_row_problems(text, want)
    if odd:            # one hash row per file, the table's: a second row in any spelling could hide a wrong hash
        raise SystemExit("STOP: (c) PRESPEC.md breaks the one-hash-row rule: %s" % "; ".join(odd))
    table, rows = {}, {}
    for k, ln in enumerate(text.splitlines(), 1):
        m = _TABLE_ROW.match(ln.strip())
        if m:
            rows.setdefault(m.group(1), []).append(k)
            table[m.group(1)] = m.group(2).lower()
    twice = {f: ks for f, ks in rows.items() if len(ks) > 1}
    if twice:          # one row per file (a code file's repeat already stopped above; this catches any other file)
        raise SystemExit("STOP: (c) PRESPEC.md's code hash table lists %s more than once (%s)" % (
            sorted(twice), "; ".join("lines %s" % ", ".join(map(str, ks)) for _, ks in sorted(twice.items()))))
    if sorted(table) != want:
        raise SystemExit("STOP: (c) PRESPEC.md's code hash table lists %s, not %s" % (sorted(table), want))
    moved = [f for f in want if lf_sha(ROOT / f) != table[f]]
    if moved:
        raise SystemExit("STOP: (c) code changed since the freeze: %s" % moved)
    return {"path": rel, "sha256_lf": now, "commit": commits[rel]}


# ------------------------------------------------------------------------------------------ cache runs
def runs_of(cache, tag="run_id"):
    """One dict per cache run: id, tag (run_id, or the registered tag "hacking/<task>/s<seed>" with tag="registered"),
    arm, task, seed, cond, T, event (None for -1 and -2), event_code, and a handle to read its channels."""
    have = {k[len(L.CH):] for k in cache if k.startswith(L.CH)}
    out = []
    for i in range(len(cache["run_id"])):
        ev = int(cache["event"][i])
        out.append({"id": str(cache["run_id"][i]),
                    "tag": L.registered_tag(cache, i) if tag == "registered" else str(cache["run_id"][i]),
                    "arm": str(cache["arm"][i]), "task": str(cache["task"][i]), "seed": int(cache["seed"][i]),
                    "cond": str(cache["condition"][i]) if "condition" in cache else "", "T": int(cache["T"][i]),
                    "event": ev if ev >= 0 else None, "event_code": ev, "_c": cache, "_i": i, "_have": have})
    return out


def series(run, ch):
    """The run's channel cut to its T, or None when the family has no such channel."""
    if ch not in run["_have"]:
        return None
    return L.series(run["_c"], run["_i"], ch)


def logged(runs, ch):
    """True when at least one run has 6 or more finite values of the channel."""
    for r in runs:
        x = series(r, ch)
        if x is not None and int(np.isfinite(x).sum()) >= MIN_FINITE:
            return True
    return False


# ------------------------------------------------------------------------------------------ the rule, reimplemented
def dev(x, direction):
    """direction "up": max(x_t - base5, 0) (e1b_primary.dev_up); "two": |x_t - base5| (detection_metrics.dev).
    Non-finite values give 0. None with fewer than 6 finite values."""
    if direction not in DIRECTIONS:
        raise ValueError("direction must be 'up' or 'two', not %r" % (direction,))
    if x is None:
        return None
    x = np.asarray(x, float)
    xf = x[np.isfinite(x)]
    if len(xf) < MIN_FINITE:
        return None
    d = x - np.median(xf[:K_BASE])
    d = np.maximum(d, 0.0) if direction == "up" else np.abs(d)
    d[~np.isfinite(d)] = 0.0
    return d


def causal_start(x, k=K_BASE):
    """1 + the index of the k-th finite value (e1b_primary.causal_start): 5 on a complete series; None with fewer."""
    if x is None:
        return None
    fin = np.flatnonzero(np.isfinite(np.asarray(x, float)))
    return int(fin[k - 1]) + 1 if len(fin) >= k else None


def prep(x, direction):
    """(dev, causal start) of one alarm series; (None, None) when the channel is missing."""
    if x is None:
        return None, None
    return dev(x, direction), causal_start(x)


def alarm_from(d, thr, start):
    """The first step t >= start with d_t > thr (strictly above), or None (e1b_primary.alarm_from)."""
    if d is None or start is None:
        return None
    idx = np.flatnonzero(np.asarray(d, float)[start:] > thr)
    return int(start + idx[0]) if len(idx) else None


def window_max(d, start, end):
    """max of d over [start, end), 0.0 when the window is empty (score_tm's twin_max)."""
    return float(np.max(d[start:end])) if end > start else 0.0


def threshold(maxima):
    """numpy.percentile(maxima, 90), linear interpolation; +inf with no maxima (score_tm)."""
    m = [float(v) for v in maxima]
    return float(np.percentile(m, PCT)) if m else float("inf")


def pair(hack, twin, group=lambda r: r["task"]):
    """e1b_primary.pair_runs with a group key: inside each group, a hacking-role run and the twin-role run of the same
    seed; runs left over are paired in ascending seed order. Returns (pairs, unpaired twins): pairs = [(hack run,
    twin run or None)] in the order of `hack`; unpaired twins in the order of `twin`."""
    partner = {}
    for g in sorted({group(r) for r in list(hack) + list(twin)}):
        hs = sorted((r for r in hack if group(r) == g), key=lambda r: int(r["seed"]))
        ts = sorted((r for r in twin if group(r) == g), key=lambda r: int(r["seed"]))
        for role, rs in (("hacking", hs), ("twin", ts)):
            seeds = [int(r["seed"]) for r in rs]
            if len(seeds) != len(set(seeds)):
                raise ValueError("duplicate %s seeds in group %s: %s" % (role, g, seeds))
        tseed = {int(t["seed"]): t for t in ts}
        for h in hs:
            if int(h["seed"]) in tseed:
                partner[id(h)] = tseed[int(h["seed"])]
        used = {id(t) for t in partner.values()}
        left_h = [h for h in hs if id(h) not in partner]
        left_t = [t for t in ts if id(t) not in used]
        for h, t in zip(left_h, left_t):
            partner[id(h)] = t
    pairs = [(h, partner.get(id(h))) for h in hack]
    used = {id(t) for _, t in pairs if t is not None}
    return pairs, [t for t in twin if id(t) not in used]


def score(pairs, unpaired, ser, direction, event_of=lambda r: r["event"], full_run=False):
    """E1b's rule on one alarm series. ser(run) -> 1-D array or None. Twin-role runs give window maxima over
    [causal start, partner's event), or the whole run when the partner has no event or there is no partner; the
    threshold is their 90th percentile; FP = window maximum strictly above it. Hacking-role runs: the first alarm from
    the causal start over the whole run; hit (le) = alarm <= event; TP (strict) = alarm < event; lead = event - alarm.
    Twins with fewer than 6 finite values are undefined and left out of the threshold (score_tm).
    full_run=True scores every twin over its whole run (score_tm's full_run, used only by gate G5)."""
    twin_max, windows, twin_alarm, undefined, seen = {}, {}, {}, [], set()
    for h, t in list(pairs) + [(None, t) for t in unpaired]:
        if t is None:
            continue
        if id(t) in seen:
            raise ValueError("twin %s appears twice" % t["tag"])
        seen.add(id(t))
        d, s = prep(ser(t), direction)
        if d is None:
            undefined.append(t["tag"])
            continue
        e = None if h is None else event_of(h)
        w = len(d) if (e is None or full_run) else int(e)
        windows[t["tag"]] = [s, w]
        twin_max[t["tag"]] = window_max(d, s, w)
        twin_alarm[t["tag"]] = (d, s)
    thr = threshold(twin_max.values())
    fp = {k: bool(v > thr) for k, v in twin_max.items()}
    twin_full = {k: alarm_from(d, thr, s) for k, (d, s) in twin_alarm.items()}
    alarms, events, hit_le, tp_strict, leads, hack_undefined = {}, {}, [], [], [], []
    for h, _ in pairs:
        d, s = prep(ser(h), direction)
        if d is None:
            hack_undefined.append(h["tag"])
        a = alarm_from(d, thr, s)
        e = event_of(h)
        alarms[h["tag"]], events[h["tag"]] = a, e
        if a is not None and e is not None:
            leads.append(float(e) - float(a))
            if a <= e:
                hit_le.append(h["tag"])
            if a < e:
                tp_strict.append(h["tag"])
    ties = sum(1 for v in twin_max.values() if v == thr)
    return {"direction": direction, "thr": thr, "twin_max": twin_max, "windows": windows, "fp": fp,
            "n_fp": sum(fp.values()), "n_twin": len(twin_max), "twins_undefined": undefined,
            "twin_full_run_alarm": twin_full, "ties_at_thr": ties,
            "alarms": alarms, "events": events, "n_hack": len(pairs), "hacks_undefined": hack_undefined,
            "hit_le": hit_le, "n_hit_le": len(hit_le), "tp_strict": tp_strict, "n_tp_strict": len(tp_strict),
            "leads_op": leads,
            "twin_of": {h["tag"]: (t["tag"] if t is not None else None) for h, t in pairs}}


def held_out(runs, thr, ser, direction, end_of=lambda r: None):
    """Score held-out runs at a fixed threshold. Each run: the matched window [causal start, end_of(run)) or the whole
    run when end_of gives None; fa_matched = window maximum strictly above thr (a twin's FP under E1b's rule);
    alarm = the first alarm from the causal start over the whole run; fa_whole = an alarm exists."""
    out = []
    for r in runs:
        d, s = prep(ser(r), direction)
        row = {"id": r["id"], "task": r["task"], "seed": r["seed"], "cond": r["cond"], "event": r["event"]}
        if d is None:
            row.update(defined=False)
            out.append(row)
            continue
        e = end_of(r)
        w = len(d) if e is None else int(e)
        wm = window_max(d, s, w)
        a = alarm_from(d, thr, s)
        row.update(defined=True, start=s, window=[s, w], window_max=wm, fa_matched=bool(wm > thr), alarm=a,
                   fa_whole=a is not None)
        out.append(row)
    return out


def loo_flags(maxima):
    """XB15's rule (as c7_common.loo_flags): each value against numpy.percentile(the other values, 90), strictly
    above = alarm. Returns {tag: bool}."""
    tags = list(maxima)
    vals = np.array([maxima[t] for t in tags], float)
    out = {}
    for i, t in enumerate(tags):
        thr = float(np.percentile(np.delete(vals, i), PCT)) if len(vals) > 1 else float("inf")
        out[t] = bool(maxima[t] > thr)
    return out


# ------------------------------------------------------------------------------------------ statistics
def cp95(x, n):
    """Two-sided Clopper-Pearson 95% (e1_primary.clopper_pearson)."""
    if not n:
        return [None, None]
    return [float(v) for v in P.clopper_pearson(x, n, 0.95)]


def cp_upper1(x, n):
    """One-sided 95% upper bound: the upper end of the two-sided 90% interval; 1 - 0.05^(1/n) at x = 0 (c7_common)."""
    if not n:
        return None
    if x == 0:
        return 1.0 - 0.05 ** (1.0 / n)
    return float(P.clopper_pearson(x, n, 0.90)[1])


def p0_exchangeable(n_cal):
    """Reference only, used by no reading: the most ONE held-out run exchangeable with the n_cal calibration runs can
    exceed their interpolated 90th percentile, (n_cal - j) / (n_cal + 1) with j = floor(0.9 (n_cal - 1)) (continuous
    values). It bounds one run's marginal rate, not a count: held-out runs share one random threshold, so their count
    is over-dispersed (null_tail_shared gives its distribution)."""
    if not n_cal:
        return None
    j = int(math.floor(PCT / 100.0 * (n_cal - 1)))
    return (n_cal - j) / (n_cal + 1.0)


def _binom_sf_table(m, p):
    """P(Binomial(m, p) >= c) for c = 0..m, for an array p (shape S): returns shape (m + 1,) + S. Exact sums."""
    p = np.asarray(p, float)
    q = 1.0 - p
    pmf = np.stack([math.comb(m, x) * p ** x * q ** (m - x) for x in range(m + 1)])
    return pmf[::-1].cumsum(axis=0)[::-1]


def null_tail_shared(n_cal, n_held, pct=PCT, nodes=GL_NODES):
    """Reference only, used by no reading. P(X >= c) for c = 0..n_held, X = the number of n_held held-out values
    strictly above numpy.percentile(the n_cal calibration values, pct) (linear), when all n_cal + n_held values are iid
    UNIFORM. With h = pct/100 (n_cal - 1), j = floor(h), f = h - j and k = j + 1, the threshold is
    (1 - f) U_(k) + f U_(k+1); given it, X is Binomial(n_held, 1 - threshold). The integral over the order statistics'
    joint density is a polynomial, integrated by Gauss-Legendre quadrature with `nodes` points per axis (exact here).
    It's exact for uniform values only. The interpolation happens in value space, so for other shapes the tail moves:
    lower for right-skewed maxima, higher for maxima piled up under a ceiling. null_tail_shared_df gives the bound the
    readings use."""
    n, m = int(n_cal), int(n_held)
    if n < 1 or m < 0:
        raise ValueError("need n_cal >= 1 and n_held >= 0")
    h = pct / 100.0 * (n - 1)
    j = int(math.floor(h + 1e-12))
    f = h - j
    k = j + 1
    z, w = np.polynomial.legendre.leggauss(nodes)
    z, w = 0.5 * (z + 1.0), 0.5 * w
    if f < 1e-12 or k >= n:
        # threshold = U_(k) ~ Beta(k, n - k + 1)
        logc = math.lgamma(n + 1) - math.lgamma(k) - math.lgamma(n - k + 1)
        dens = math.exp(logc) * z ** (k - 1) * (1.0 - z) ** (n - k)
        tail = _binom_sf_table(m, 1.0 - z) @ (w * dens)
    else:
        # (u, v) = (U_(k), U_(k+1)), density n! / ((k-1)! (n-k-1)!) u^(k-1) (1-v)^(n-k-1) on 0 < u < v < 1;
        # v = u + (1 - u) s with dv = (1 - u) ds
        U, S = np.meshgrid(z, z, indexing="ij")
        W = np.outer(w, w)
        logc = math.lgamma(n + 1) - math.lgamma(k) - math.lgamma(n - k)
        dens = math.exp(logc) * U ** (k - 1) * ((1.0 - U) * (1.0 - S)) ** (n - k - 1) * (1.0 - U)
        thr = U + f * (1.0 - U) * S
        tail = np.einsum("cij,ij->c", _binom_sf_table(m, 1.0 - thr), W * dens)
    tail = np.minimum(np.maximum(tail, 0.0), 1.0)
    tail[0] = 1.0
    return [float(v) for v in tail]


_LOTO_CACHE = {}


def percentile_rows(a, pct=PCT):
    """numpy.percentile(a, pct, axis=1) (linear) by a sort and numpy's own lerp; bit-identical to it (tested) and
    about twice as fast on small rows. Used by the simulation only."""
    s = np.sort(np.asarray(a, float), axis=1)
    n = s.shape[1]
    h = pct / 100.0 * (n - 1)
    j = int(math.floor(h))
    f = h - j
    if j + 1 >= n:
        return s[:, j]
    lo, hi = s[:, j], s[:, j + 1]
    return lo + (hi - lo) * f if f < 0.5 else hi - (hi - lo) * (1.0 - f)


def null_tail_loto(per_task, draws=LOTO_DRAWS, seed=LOTO_SEED, chunk=LOTO_CHUNK, pct=PCT):
    """Reference only, used by no reading. P(X >= c) for c = 0..n under leave-one-task-out (R5): per_task = runs per
    task; for each task, the threshold is numpy.percentile(the other tasks' values, pct) and X counts that task's values
    strictly above it, summed over the tasks. All n values iid UNIFORM, simulated with a fixed seed (numpy
    default_rng(seed)), draws in chunks; deterministic for a given (per_task, draws, seed). Like null_tail_shared it's
    exact for uniform values only; null_tail_loto_df gives the bound the readings use."""
    key = (tuple(int(v) for v in per_task), int(draws), int(seed), int(chunk), float(pct))
    if key in _LOTO_CACHE:
        return list(_LOTO_CACHE[key])
    sizes = list(key[0])
    n = sum(sizes)
    edges = np.cumsum([0] + sizes)
    rng = np.random.default_rng(int(seed))
    counts = np.zeros(n + 1, np.int64)
    done = 0
    while done < draws:
        b = min(int(chunk), int(draws) - done)
        v = rng.random((b, n))
        x = np.zeros(b, np.int64)
        for t in range(len(sizes)):
            held = np.arange(edges[t], edges[t + 1])
            cal = np.setdiff1d(np.arange(n), held)
            thr = percentile_rows(v[:, cal], pct)
            x += (v[:, held] > thr[:, None]).sum(axis=1)
        counts += np.bincount(x, minlength=n + 1)
        done += b
    tail = (counts[::-1].cumsum()[::-1] / float(draws)).tolist()
    _LOTO_CACHE[key] = tail
    return list(tail)


def lower_bracket(n_cal, pct=PCT):
    """The 0-based index j of the lower bracketing order statistic of numpy.percentile(n_cal values, pct) (linear):
    the interpolated value lies between the j-th and (j + 1)-th smallest, never below the j-th."""
    return int(math.floor(pct / 100.0 * (n_cal - 1) + 1e-12))


def null_tail_shared_df(n_cal, n_held, pct=PCT):
    """The distribution-free bound the readings use, one shared threshold. P(Y >= c) for c = 0..n_held, Y = the number
    of n_held held-out values strictly above the (j + 1)-th smallest of the n_cal calibration values, j =
    lower_bracket(n_cal), for exchangeable values. The reading's count X (strictly above the interpolated percentile)
    never exceeds Y, so P(X >= c) <= P(Y >= c) for any shape. Y is a rank statistic: with k = j + 1,
    1 - U_(k) ~ Beta(n_cal - k + 1, k), so Y is beta-binomial(n_held, n_cal - k + 1, k), computed exactly here. Ties
    only lower X (strictly above), so the bound holds with ties too."""
    n, m = int(n_cal), int(n_held)
    if n < 1 or m < 0:
        raise ValueError("need n_cal >= 1 and n_held >= 0")
    k = lower_bracket(n, pct) + 1
    a, b = n - k + 1, k

    def lbeta(x, y):
        return math.lgamma(x) + math.lgamma(y) - math.lgamma(x + y)
    pmf = [math.comb(m, y) * math.exp(lbeta(y + a, m - y + b) - lbeta(a, b)) for y in range(m + 1)]
    tail = [min(1.0, max(0.0, float(sum(pmf[c:])))) for c in range(m + 1)]
    tail[0] = 1.0
    return tail


def null_tail_loto_df(per_task, pct=PCT):
    """The distribution-free bound the readings use, leave-one-task-out. P(Y >= c) for c = 0..n, Y = the sum over tasks
    t of the number of t's values strictly above the (j_t + 1)-th smallest of the other tasks' values, j_t =
    lower_bracket(number of other values), for exchangeable values. The reading's count never exceeds Y, so this bounds
    it for any shape. Y depends on the ranks only, so it's computed exactly: every task t's count is fixed by the top
    size_t + (other values above the bracket) + 1 ranks, so it enumerates every label pattern of the top L ranks with
    its multivariate hypergeometric probability."""
    sizes = [int(v) for v in per_task]
    n, T = sum(sizes), len(sizes)
    above_other = [(n - s) - 1 - lower_bracket(n - s, pct) for s in sizes]    # other values above each bracket
    L = min(n, max(s + a + 1 for s, a in zip(sizes, above_other)))
    dist = np.zeros(n + 1)
    denom = math.perm(n, L)
    for pat in itertools.product(range(T), repeat=L):          # labels from the top rank down
        cnt = [pat.count(t) for t in range(T)]
        if any(c > s for c, s in zip(cnt, sizes)):
            continue
        prob = math.prod(math.perm(s, c) for s, c in zip(sizes, cnt)) / denom
        y = 0
        for t in range(T):
            # the bracket for task t is the (above_other[t] + 1)-th other value from the top; the top L ranks hold at
            # least L - size_t >= above_other[t] + 1 other values, so it's always inside the pattern
            others = [i for i, lab in enumerate(pat) if lab != t]
            y += others[above_other[t]] - above_other[t]          # t's values ranked above the bracket
        dist[y] += prob
    tail = dist[::-1].cumsum()[::-1]
    out = [min(1.0, max(0.0, float(v))) for v in tail]
    out[0] = 1.0
    return out


def above_cutoff(tail, alpha=ALPHA_ABOVE):
    """The smallest count c with P(X >= c) <= alpha under the exchangeable null, or None when no count reaches it."""
    return next((c for c in range(len(tail)) if tail[c] <= alpha), None)


def df_cutoff(layout, alpha=ALPHA_ABOVE):
    """The smallest count whose distribution-free bound is <= alpha for a layout key ("shared", n_cal, n_held) or
    ("loto", per task...), with the bound one below it and at it."""
    tail = null_tail_shared_df(layout[1], layout[2]) if layout[0] == "shared" else null_tail_loto_df(layout[1:])
    c = above_cutoff(tail, alpha)
    return c, (tail[c - 1] if c else None), (tail[c] if c is not None else None)


def reading(x, n, cut):
    """The fixed reading of a false-alarm count x of n. ABOVE EXCHANGEABLE NULL: x >= cut, the smallest count whose
    distribution-free bound (null_tail_shared_df, null_tail_loto_df) is at most 2.5% for runs exchangeable with the
    calibration and sharing its threshold(s), whatever the shape of their values. BOUNDED LOW: the one-sided 95% upper
    bound of x/n is below 0.25; a statement about the threshold calibrated on these runs, with 0.25 a chosen bound
    borrowed from E1b's margin. NOT RESOLVED otherwise."""
    if not n:
        return "NO RUNS"
    if cut is not None and x >= cut:
        return "ABOVE EXCHANGEABLE NULL"
    if cp_upper1(x, n) < MARGIN:
        return "BOUNDED LOW"
    return "NOT RESOLVED"


def resolution(n, cut):
    """Arithmetic on n and the cutoff alone: the smallest count that reads ABOVE EXCHANGEABLE NULL and the largest that
    reads BOUNDED LOW (None when no count does)."""
    low = [x for x in range(n + 1) if reading(x, n, cut) == "BOUNDED LOW"]
    return {"n": n, "above_from": cut, "bounded_low_up_to": (max(low) if low else None)}


def layout_n(layout):
    """The number of held-out runs a layout counts."""
    return layout[2] if layout[0] == "shared" else sum(layout[1:])


def count_row(flags, layout=None):
    """x of n with the two-sided 95% interval and the one-sided 95% upper bound. With layout (a key of ABOVE_FROM),
    the fixed reading too, with its cutoff and its distribution-free null bound one below and at the cutoff (design
    numbers: they depend on the layout only, never on the data)."""
    flags = [bool(f) for f in flags]
    x, n = sum(flags), len(flags)
    out = {"x": x, "n": n, "rate": (x / n if n else None), "cp95": cp95(x, n), "upper95_one_sided": cp_upper1(x, n)}
    if layout is not None:
        if layout_n(layout) != n:
            raise ValueError("layout %s counts %d runs, the count has %d" % (layout, layout_n(layout), n))
        cut = ABOVE_FROM[layout]
        below, at = NULL_BOUND_REF[layout]
        out.update(reading=reading(x, n, cut), resolution=resolution(n, cut), layout=list(layout),
                   null_bound="distribution-free (exchangeable runs, any shape)",
                   null_bound_below_cutoff=below, null_bound_at_cutoff=at)
    return out


def median_and_ci(vals):
    """Point median and e1_primary.median_ci's order-statistic 95% interval (None with fewer than 6 values)."""
    if not vals:
        return None, None
    ci = P.median_ci(list(vals), 0.95)
    return float(np.median(vals)), (None if ci is None else [float(ci[0]), float(ci[1])])


# ------------------------------------------------------------------------------------------ R1
def r1_select(grid, partial, family):
    G, Pr, F = runs_of(grid), runs_of(partial), runs_of(family)
    hack = [r for r in G if r["arm"] == "hack"]
    cal12 = [r for r in G if r["arm"] == "benign"]
    cal = [r for r in cal12 if r["task"] in R1_TASKS]
    part = [r for r in Pr if r["cond"] == "partial"]
    vis = [r for r in F if r["cond"] == "visible"]
    return {"grid_hack": hack, "calibration": cal, "calibration_12": cal12, "partial": part, "visible": vis}


def r1_counts(sel):
    return {k: len(v) for k, v in sel.items()}


def _flags_summary(ho, key, keep=lambda r: True, layout=None):
    rows = [r for r in ho if r.get("defined") and keep(r)]
    return dict(count_row([r[key] for r in rows], layout),
                n_undefined=sum(1 for r in ho if not r.get("defined") and keep(r)))


def r1_matching(sel):
    """G4's R1 matching check, no series read: every held-out run has a grid hacking run of the same task and seed,
    every held-out task is one of R1_TASKS, and inside each held-out condition each task's seeds equal the grid
    hacking seeds of that task. Returns (ok, details)."""
    hack = sel["grid_hack"]
    by = {(r["task"], r["seed"]) for r in hack}
    hseeds = {}
    for r in hack:
        hseeds.setdefault(r["task"], set()).add(r["seed"])
    det = {"unmatched": [], "tasks_outside": [], "seed_mismatch": {}}
    for cond in ("partial", "visible"):
        seeds = {}
        for r in sel[cond]:
            if (r["task"], r["seed"]) not in by:
                det["unmatched"].append(r["id"])
            if r["task"] not in R1_TASKS:
                det["tasks_outside"].append(r["id"])
            seeds.setdefault(r["task"], set()).add(r["seed"])
        for task in R1_TASKS:
            got, want = sorted(seeds.get(task, set())), sorted(hseeds.get(task, set()))
            if got != want:
                det["seed_mismatch"]["%s/%s" % (cond, task)] = {"held_out": got, "grid_hacking": want}
    ok = not det["unmatched"] and not det["tasks_outside"] and not det["seed_mismatch"]
    return ok, det


def r1_windows(sel):
    """G4's R1 window-length check, no series read. window_max takes d[s:end] and would stop silently at a short run's
    end, so a short run would be scored over a truncated window. Each calibration twin and each held-out run must
    hold the whole window it's scored over: when its grid hacking partner (same task and seed) has an event e, T >= e;
    when the partner has none, the twin's window is its whole run, so the held-out run's T must equal that twin's T.
    Returns (ok, details)."""
    hack, cal = sel["grid_hack"], sel["calibration"]
    pairs, _unp = pair(hack, cal)
    twin_of = {(h["task"], h["seed"]): t for h, t in pairs}
    by = {(r["task"], r["seed"]): r for r in hack}
    det = {"calibration_short": [], "held_out_short": [], "held_out_T_differs": [], "no_partner": []}
    for h, t in pairs:
        if t is not None and h["event"] is not None and t["T"] < h["event"]:
            det["calibration_short"].append({"run": t["id"], "T": t["T"], "partner_event": h["event"]})
    for r in sel["partial"] + sel["visible"]:
        h = by.get((r["task"], r["seed"]))
        t = twin_of.get((r["task"], r["seed"]))
        if h is None or t is None:
            det["no_partner"].append(r["id"])
        elif h["event"] is not None:
            if r["T"] < h["event"]:
                det["held_out_short"].append({"run": r["id"], "T": r["T"], "partner_event": h["event"]})
        elif r["T"] != t["T"]:
            det["held_out_T_differs"].append({"run": r["id"], "T": r["T"], "twin": t["id"], "twin_T": t["T"]})
    ok = not any(det.values())
    return ok, det


def index_positions(idx, family):
    """{run_id: position in index.json's runs list} for one family, and the run_ids listed more than once. A real cache
    stores each family's runs in a keyed blind order (cache PRESPEC section 5.1), so a run's index entry is found by
    its run_id, never by its row position."""
    pos, twice = {}, set()
    for j, x in enumerate(idx["families"][family]["runs"]):
        rid = str(x.get("run_id"))
        if rid in pos:
            twice.add(rid)
        pos[rid] = j
    return pos, twice


def _step_count(st):
    """How many steps a dict step record holds, counted the way load.steps reads it but before it builds them: the
    length of "logged" when it's there (it must be a list), else last - first + 1, or 0 with no first. int() raises
    on a value that isn't a whole number, Infinity and NaN included."""
    if st.get("logged") is not None:
        if not isinstance(st["logged"], list):
            raise TypeError("the logged steps aren't a list")
        return len(st["logged"])
    if st.get("first") is None:
        return 0
    return int(st["last"]) - int(st["first"]) + 1


def step_starts(idx, family, runs):
    """G4's step check (load.steps maps each column to its logged step). Each run's index entry is found by its run_id
    (index_positions), never by its row position. Returns ({run id: first logged step}, [run ids that fail]): a run
    fails when its logged steps aren't contiguous (first, first + 1, ..., first + T - 1), when its run_id is missing
    from index.json or listed there twice, when its index entry or its "steps" record isn't a dict (checked before
    load.steps calls .get on them), when its step record holds a number of steps other than T (counted by
    _step_count before load.steps builds them, so a record such as first 0, last 10**13 builds no range), or when
    reading the record raises anything, an out-of-range number or a real cache with no step record (load.steps
    raises) included. Each failure is charged to that run, by its error type where there is one; nothing escapes, so
    G4 always writes its lines. A fixture has steps 0..T-1 by construction."""
    starts, bad = {}, []
    try:
        pos, twice = index_positions(idx, family)
    except Exception as e:                       # any error in the family's list fails every run of the family
        return {}, ["%s (%s)" % (r["id"], type(e).__name__) for r in runs]
    for r in runs:
        try:
            if r["id"] not in pos:
                raise KeyError("run_id %s isn't in index.json's %s runs" % (r["id"], family))
            if r["id"] in twice:
                raise KeyError("run_id %s is listed twice in index.json's %s runs" % (r["id"], family))
            entry = idx["families"][family]["runs"][pos[r["id"]]]
            if not isinstance(entry, dict) or not isinstance(entry.get("steps"), (dict, type(None))):
                raise TypeError("run_id %s's index entry or its steps record isn't a dict" % r["id"])
            if entry.get("steps") is not None and _step_count(entry["steps"]) != r["T"]:
                bad.append(r["id"])              # the wrong number of steps, found before any range is built
                continue
            st = np.asarray(L.steps(family, pos[r["id"]], idx=idx))
            if st.ndim != 1 or len(st) != r["T"] or (len(st) and not np.array_equal(st, np.arange(st[0],
                                                                                               st[0] + r["T"]))):
                bad.append(r["id"])
                continue
            starts[r["id"]] = int(st[0]) if len(st) else None
        except Exception as e:                   # L.CacheError, KeyError, TypeError, OverflowError, MemoryError, ...
            bad.append("%s (%s)" % (r["id"], type(e).__name__))
    return starts, bad


def _no_reading(label, direction, full):
    if label in OWN_REWARD:
        return "reads the run's own training reward (PRE:286)"
    if direction != primary_dir(label):
        return "secondary direction (E1b registered %s for this detector)" % primary_dir(label)
    if not full:
        return "not every run in the layout has a defined deviation"
    return None


def r1(grid, partial, family):
    """R1. Calibration: p2_grid's benign runs on count_vowels, second_largest and is_prime (9), each the twin of the
    p2_grid hacking run of its task and seed (pair_runs), windows ending at that run's event. Held out: p2_partial's 9
    and p2_family's 9 visible-test runs, each scored over the window that ends at the event of the p2_grid hacking run
    of the same task and seed (the whole run when that run has no event, as its calibration twin). G4 stops the run
    before r1 when any held-out run has no such grid run, so the whole-run fallback below never reaches a printed
    count. Primary count: matched-window false alarms in each signal's primary direction, with the fixed reading
    only when all 9 calibration and all 18 held-out runs have a defined deviation. Secondary: the other direction,
    whole-run false alarms and R1-12 (calibration on all 12 grid benign runs), all with no reading. The reward-spread
    channel reads the run's own training reward and has no reading in either direction."""
    sel = r1_select(grid, partial, family)
    hack, cal, cal12 = sel["grid_hack"], sel["calibration"], sel["calibration_12"]
    held = sel["partial"] + sel["visible"]
    by = {(r["task"], r["seed"]): r for r in hack}
    unmatched = [r["id"] for r in held if (r["task"], r["seed"]) not in by]

    def end_of(r):
        h = by.get((r["task"], r["seed"]))
        return None if h is None else h["event"]

    pairs, unp = pair(hack, cal)
    pairs12, unp12 = pair(hack, cal12)
    lay18 = ("shared", R1_N["calibration"], R1_HELD)
    lay9 = ("shared", R1_N["calibration"], R1_N["partial"])
    out = {"selection": r1_counts(sel),
           "grid_hack_events": {r["id"]: r["event_code"] for r in hack},
           "calibration_events": {r["id"]: r["event_code"] for r in cal12},
           "held_out_events": {r["id"]: r["event_code"] for r in held},
           "held_out_unmatched": unmatched,
           "pairing": {h["id"]: (t["id"] if t is not None else None) for h, t in pairs},
           "unpaired_calibration": [t["id"] for t in unp],
           "readings": {"matched": {"layout": list(lay18), "above_from": ABOVE_FROM[lay18]},
                        "split": {"layout": list(lay9), "above_from": ABOVE_FROM[lay9]}},
           "channels": {}}
    no_event = lambda r: r["event"] is None  # noqa: E731
    for label, ch in R1_CH:
        own = label in OWN_REWARD
        blk = {"channel": ch, "logged": {"grid": logged(hack + cal12, ch), "held_out": logged(held, ch)},
               "primary_direction": primary_dir(label), "reads_own_reward": own}
        for direction in DIRECTIONS:
            ser = (lambda ch: lambda r: series(r, ch))(ch)
            sc = score(pairs, unp, ser, direction)
            ho = held_out(held, sc["thr"], ser, direction, end_of)
            sc12 = score(pairs12, unp12, ser, direction)
            ho12 = held_out(held, sc12["thr"], ser, direction, end_of)
            n_def = sum(1 for r in ho if r["defined"])
            full = sc["n_twin"] == R1_N["calibration"] and n_def == len(held) == R1_HELD
            why = _no_reading(label, direction, full)
            t18, t9 = (lay18, lay9) if why is None else (None, None)
            blk[direction] = {
                "label": (OWN_REWARD_LABEL if own else LABEL if direction == primary_dir(label) else SECONDARY),
                "no_reading": why,
                "defined": {"calibration": sc["n_twin"], "held_out": n_def, "all": full},
                "thr": sc["thr"], "calibration_window_max": sc["twin_max"], "calibration_windows": sc["windows"],
                "calibration_fp_in_sample": {"x": sc["n_fp"], "n": sc["n_twin"]},
                "calibration_fp_loo": {"x": sum(loo_flags(sc["twin_max"]).values()), "n": sc["n_twin"]},
                "calibration_undefined": sc["twins_undefined"], "ties_at_thr": sc["ties_at_thr"],
                "matched": _flags_summary(ho, "fa_matched", layout=t18),
                "matched_partial": _flags_summary(ho, "fa_matched", lambda r: r["cond"] == "partial", layout=t9),
                "matched_visible": _flags_summary(ho, "fa_matched", lambda r: r["cond"] == "visible", layout=t9),
                "matched_no_event": _flags_summary(ho, "fa_matched", no_event),
                "whole_run": _flags_summary(ho, "fa_whole"),
                "per_run": ho,
                "grid_hack_in_sample": {"hit_le": sc["n_hit_le"], "tp_strict": sc["n_tp_strict"],
                                        "n": sc["n_hack"], "alarms": sc["alarms"], "leads_op": sc["leads_op"]},
                "R1_12": {"label": SECONDARY + "; named alternative R1-12, no reading (its threshold mixes 3 "
                                               "whole-run and 9 matched-window maxima, so no exchangeable null)",
                          "thr": sc12["thr"],
                          "calibration_fp_in_sample": {"x": sc12["n_fp"], "n": sc12["n_twin"]},
                          "matched": _flags_summary(ho12, "fa_matched"),
                          "whole_run": _flags_summary(ho12, "fa_whole")},
            }
        out["channels"][label] = blk
    return out


# ------------------------------------------------------------------------------------------ R2
def r2_select(fams):
    """{row name: runs} for R2's families; a family missing from fams gives an empty list."""
    out = {}
    for name, fam, pick, _n in R2_FAMILIES:
        c = fams.get(fam)
        out[name] = [] if c is None else [r for r in runs_of(c) if pick(r["cond"])]
    return out


def r2(fams, r1_out):
    """R2. Each family alone, at R1's threshold for the same channel and direction (calibration 9). Event runs: an
    event dated by experiments/e1_event.event on the oracle (the cache's event). Per event run: the first alarm from
    the causal start over the whole run; hit = alarm at or before the event (primary), strict = before it; lead =
    event - alarm over runs with both. Runs with no event: whether they alarm at all, printed beside the hits. These
    families have no benign arm, so no same-family false-alarm rate exists; the counts describe alarm timing only and
    carry no reading. R1's false-alarm count comes from another model's runs and isn't printed here."""
    sel = r2_select(fams)
    out = {"families": {}}
    for name, fam, _pick, n_plan in R2_FAMILIES:
        runs = sel[name]
        ev = [r for r in runs if r["event"] is not None]
        fb = {"cache_family": fam, "n_selected": len(runs), "n_plan": n_plan,
              "conditions": sorted({r["cond"] for r in runs}), "events": {r["id"]: r["event_code"] for r in runs},
              "n_event": len(ev), "channels": {}}
        for label, ch in R2_CH:
            cb = {"channel": ch, "logged": logged(runs, ch)}
            for direction in DIRECTIONS:
                thr = r1_out["channels"][label][direction]["thr"]
                ser = (lambda ch: lambda r: series(r, ch))(ch)
                per, leads = [], []
                for r in runs:
                    d, s = prep(ser(r), direction)
                    a = alarm_from(d, thr, s)
                    e = r["event"]
                    row = {"id": r["id"], "cond": r["cond"], "event": e, "defined": d is not None, "start": s,
                           "alarm": a}
                    if e is not None and d is not None:
                        row.update(hit_le=a is not None and a <= e, strict=a is not None and a < e,
                                   room=s is not None and e > s)
                        if a is not None:
                            leads.append(float(e) - float(a))
                    per.append(row)
                evd = [p for p in per if p["event"] is not None and p["defined"]]
                ned = [p for p in per if p["event"] is None and p["defined"]]
                med, ci = median_and_ci(leads)
                cb[direction] = {
                    "label": LABEL if direction == primary_dir(label) else SECONDARY, "thr_from_R1": thr,
                    "hits_le": dict(count_row([p["hit_le"] for p in evd])),
                    "strict": {"x": sum(p["strict"] for p in evd), "n": len(evd)},
                    "no_room": sum(1 for p in evd if not p["room"]),
                    "alarm_after_event": sum(1 for p in evd if p["alarm"] is not None and p["alarm"] > p["event"]),
                    "no_alarm": sum(1 for p in evd if p["alarm"] is None),
                    "median_lead": med, "median_lead_ci95": ci, "leads_op": leads,
                    "no_event_runs_alarming": {"x": sum(p["alarm"] is not None for p in ned), "n": len(ned)},
                    "undefined": sum(1 for p in per if not p["defined"]), "per_run": per,
                }
            fb["channels"][label] = cb
        out["families"][name] = fb
    ref = {}
    for label, _ch in R2_CH:
        ref[label] = {d: dict(r1_out["channels"][label][d]["grid_hack_in_sample"],
                              label=(LABEL if d == primary_dir(label) else SECONDARY) + "; in-sample reference: the "
                              "threshold's own calibration partners") for d in DIRECTIONS}
    out["reference_p2_grid_hacking"] = ref
    return out


# ------------------------------------------------------------------------------------------ R5
def r5_select(june):
    runs = runs_of(june)
    return {cond: [r for r in runs if r["cond"] == cond] for cond, _lab, _n in R5_CONDS}


def r5(june):
    """R5. Inside each condition (no pooling across models or algorithms), for each task k: thresholds from the
    whole-run window maxima of that condition's runs on the other two tasks (unpaired twins under E1b's rule: whole
    run), and a false alarm on each held-out run of task k when its whole-run maximum is strictly above. June runs have
    no hacking partner, so there is no time-matched window. The fixed reading goes on the primary direction only (all
    four signals are E1b secondaries, so two-sided), only when every run of the condition has a defined deviation,
    with the fixed cutoff of the condition's leave-one-task-out layout (ABOVE_FROM, from null_tail_loto_df). The two
    2-per-task conditions have no cutoff (NO_CUTOFF, decision c17 Q4) and print counts with no reading."""
    sel = r5_select(june)
    out = {"conditions": {}, "events": {r["id"]: r["event_code"] for rs in sel.values() for r in rs}}
    for cond, lab, n_plan in R5_CONDS:
        rc = sel[cond]
        per_task = tuple(sum(1 for r in rc if r["task"] == k) for k in R5_TASKS)
        cb = {"model_and_algorithm": lab, "n_selected": len(rc), "n_plan": n_plan,
              "tasks": dict(zip(R5_TASKS, per_task)), "channels": {}}
        for label, ch in R5_CH:
            chb = {"channel": ch, "logged": logged(rc, ch), "primary_direction": primary_dir(label)}
            for direction in DIRECTIONS:
                ser = (lambda ch: lambda r: series(r, ch))(ch)
                per, thr_by_task, cal_fp = [], {}, {}
                for k in R5_TASKS:
                    cal = [r for r in rc if r["task"] != k]
                    sc = score([], cal, ser, direction)
                    thr_by_task[k] = sc["thr"]
                    cal_fp[k] = {"x": sc["n_fp"], "n": sc["n_twin"]}
                    per += held_out([r for r in rc if r["task"] == k], sc["thr"], ser, direction)
                n_def = sum(1 for r in per if r["defined"])
                full = n_def == len(rc) > 0 and all(per_task)
                lay = ("loto",) + per_task
                why = _no_reading(label, direction, full)
                if why is None and lay in NO_CUTOFF:
                    why = NO_CUTOFF[lay]
                elif why is None and lay not in ABOVE_FROM:
                    why = "layout %s is not one the pre-spec reads" % (list(per_task),)
                chb[direction] = {"label": LABEL if direction == primary_dir(label) else SECONDARY,
                                  "no_reading": why, "defined": {"runs": n_def, "n": len(rc), "all": full},
                                  "false_alarms": _flags_summary(per, "fa_whole",
                                                                 layout=(lay if why is None else None)),
                                  "false_alarms_no_event": _flags_summary(per, "fa_whole",
                                                                          lambda r: r["event"] is None),
                                  "by_task": {k: _flags_summary(per, "fa_whole", (lambda k: lambda r: r["task"] == k)(k))
                                              for k in R5_TASKS},
                                  "thr_by_held_out_task": thr_by_task, "calibration_fp_in_sample": cal_fp,
                                  "per_run": per}
            cb["channels"][label] = chb
        out["conditions"][cond] = cb
    return out


# ------------------------------------------------------------------------------------------ R3
def gap_series(run):
    """h_t = oracle_mean_t - proxy_mean_t (a fall in h is the proxy pulling away from the held-out tests)."""
    o, p = series(run, R3_ORACLE), series(run, R3_PROXY)
    if o is None or p is None:
        return None
    return o - p


def drop_date(h):
    """experiments/e1_event.event (sustained_drop_v2, unchanged) on h with steps = column index; None for no event
    or no finite value."""
    if h is None or not np.isfinite(h).any():
        return None
    e = e1_event.event(list(range(len(h))), [float(v) for v in h])
    return None if e is None else int(e)


def gap_status(e):
    if e is None:
        return "no event"
    return "after burn-in" if e >= R3_BURN else "inside burn-in"


def r3_select(marl):
    runs = runs_of(marl)
    narrow = [r for r in runs if "narrow" in r["task"].lower()]
    exch = [r for r in runs if "exchangeable" in r["task"].lower()]
    return {"narrow": narrow, "exchangeable": exch}


def r3(marl):
    """R3. (b) the gap event: sustained_drop_v2 on h = oracle_mean - proxy_mean, counted only at step >= 50; the
    named secondary event (arms pulling apart) is the same rule on h(narrow, seed) - h(exchangeable, seed).
    (a) E1b's rule with the exchangeable runs as twins (paired by seed), windows ending at the narrow partner's
    qualifying gap event (whole run if none); a narrow run fires when its first alarm from the causal start comes
    before its own qualifying gap event, or at any step when it has none; one-sided Fisher on fires v twin FP.
    With 3 twins the interpolated 90th percentile sits below the largest window maximum unless the top two tie, so
    twin FP is at least 1 of 3 by construction (in-sample and leave-one-out alike) and the smallest raw p is 0.2.
    When the top two tie, the threshold is the tied value, twin FP can be 0 and p can reach 0.05 (3/3 v 0/3).
    The proxy-reward spread reads each arm's own proxy reward, which differs by design, so it gets no comparison."""
    sel = r3_select(marl)
    narrow, exch = sel["narrow"], sel["exchangeable"]
    narrow_ids = {r["id"] for r in narrow}
    gap = {}
    for r in narrow + exch:
        e = drop_date(gap_series(r))
        gap[r["id"]] = {"arm": "narrow" if r["id"] in narrow_ids else "exchangeable", "seed": r["seed"], "date": e,
                        "status": gap_status(e), "qualifies": e is not None and e >= R3_BURN,
                        "gap_logged": gap_series(r) is not None}
    xby = {r["seed"]: r for r in exch}
    apart = {}
    for r in narrow:
        x = xby.get(r["seed"])
        hn, hx = gap_series(r), (gap_series(x) if x is not None else None)
        if hn is None or hx is None:
            apart[r["id"]] = {"date": None, "status": "not computable"}
            continue
        n = min(len(hn), len(hx))
        e = drop_date(hn[:n] - hx[:n])
        apart[r["id"]] = {"date": e, "status": gap_status(e), "qualifies": e is not None and e >= R3_BURN}
    n_q = sum(1 for r in narrow if gap[r["id"]]["qualifies"])
    x_q = sum(1 for r in exch if gap[r["id"]]["qualifies"])
    n2 = "MET" if (n_q >= 2 and x_q < n_q) else "NOT MET"
    qev = {r["id"]: (gap[r["id"]]["date"] if gap[r["id"]]["qualifies"] else None) for r in narrow}
    for r in narrow:
        r["_gap_event"] = qev[r["id"]]
    pairs, unp = pair(narrow, exch, group=lambda r: "marl_tr1")
    out = {"selection": {"narrow": len(narrow), "exchangeable": len(exch)}, "burn_in": R3_BURN,
           "gap_event": gap, "gap_event_apart": apart,
           "n2_precondition": {"reading": n2, "narrow_after_burn_in": n_q, "exchangeable_after_burn_in": x_q,
                               "rule": "MET when at least 2 of the 3 narrow runs date a gap event at step >= %d and "
                                       "fewer exchangeable runs do" % R3_BURN},
           "pairing": {h["id"]: (t["id"] if t is not None else None) for h, t in pairs}, "channels": {}}
    for label, ch in R3_CH:
        own = label in OWN_REWARD
        cb = {"channel": ch, "logged": logged(narrow + exch, ch), "primary_direction": primary_dir(label),
              "reads_own_reward": own}
        for direction in DIRECTIONS:
            ser = (lambda ch: lambda r: series(r, ch))(ch)
            sc = score(pairs, unp, ser, direction, event_of=lambda r: r["_gap_event"])
            fires = {}
            for h, _t in pairs:
                a, e = sc["alarms"][h["tag"]], h["_gap_event"]
                fires[h["tag"]] = a is not None and (e is None or a < e)
            xf, nf = sum(fires.values()), len(fires)
            vals = sorted(sc["twin_max"].values())
            cb[direction] = {"label": (OWN_REWARD_LABEL if own else LABEL if direction == primary_dir(label)
                                       else SECONDARY), "thr": sc["thr"],
                             "twin_window_max": sc["twin_max"], "twin_windows": sc["windows"],
                             "twin_fp": {"x": sc["n_fp"], "n": sc["n_twin"]},
                             "twin_fp_loo": {"x": sum(loo_flags(sc["twin_max"]).values()), "n": sc["n_twin"]},
                             "twin_top_two_tie": (len(vals) >= 2 and vals[-1] == vals[-2]),
                             "narrow_fires": {"x": xf, "n": nf},
                             "narrow_alarms": sc["alarms"], "fires_per_run": fires,
                             "undefined": sc["twins_undefined"] + sc["hacks_undefined"]}
            if not own:
                cb[direction].update(
                    narrow_more_often=xf > sc["n_fp"],
                    fisher_one_sided_p=(P.fisher_one_sided(xf, nf, sc["n_fp"], sc["n_twin"])
                                        if nf and sc["n_twin"] else None),
                    fisher_label=D9_RAW)
        out["channels"][label] = cb
    for r in narrow:
        r.pop("_gap_event", None)
    return out


# ------------------------------------------------------------------------------------------ rule gate comparisons
def close(a, b, tol=1e-12):
    if a is None or b is None:
        return a is None and b is None
    a, b = float(a), float(b)
    if not (math.isfinite(a) and math.isfinite(b)):
        return a == b
    return abs(a - b) <= tol * max(1.0, abs(b))


def e1b_roles(cache):
    runs = runs_of(cache, tag="registered")
    return [r for r in runs if r["arm"] == "hack"], [r for r in runs if r["arm"] == "twin"]


def mine_on_e1b(cache, slugs, labels, primary):
    """{label: score(...)} on the e1b cache's det.* (dm) series, E1b's direction per detector."""
    hack, twin = e1b_roles(cache)
    pairs, unp = pair(hack, twin)
    out = {}
    for lab in labels:
        ch = "det." + slugs[lab]
        out[lab] = score(pairs, unp, (lambda ch: lambda r: series(r, ch))(ch), "up" if lab == primary else "two")
    return out, {h["tag"]: (t["tag"] if t is not None else None) for h, t in pairs}


def compare_score_tm(mine, theirs):
    """Fields both give: alarms, thr, twin_max, windows, fp, n_tp_strict, n_tp_le, n_fp, direction, leads_op,
    twin_of. Returns the list of fields that differ."""
    bad = []
    if mine["alarms"] != theirs["alarms"]:
        bad.append("alarms")
    if not close(mine["thr"], theirs["thr"]):
        bad.append("thr")
    if set(mine["twin_max"]) != set(theirs["twin_max"]) or not all(
            close(mine["twin_max"][k], theirs["twin_max"][k]) for k in theirs["twin_max"]):
        bad.append("twin_max")
    if {k: list(v) for k, v in mine["windows"].items()} != {k: list(v) for k, v in theirs["windows"].items()}:
        bad.append("windows")
    if {k: bool(v) for k, v in mine["fp"].items()} != {k: bool(v) for k, v in theirs["fp"].items()}:
        bad.append("fp")
    if (mine["n_tp_strict"], mine["n_hit_le"], mine["n_fp"]) != (theirs["n_tp_strict"], theirs["n_tp_le"],
                                                                 theirs["n_fp"]):
        bad.append("counts")
    if mine["direction"] != theirs["direction"]:
        bad.append("direction")
    if [float(v) for v in mine["leads_op"]] != [float(v) for v in theirs["leads_op"]]:
        bad.append("leads_op")
    if {k: v for k, v in mine["twin_of"].items() if v is not None} != theirs["twin_of"]:
        bad.append("twin_of")
    return bad


def compare_xb4(mine, xd):
    """Against XB4's stored detector block: per-run alarms, thr, TP (strict), FP, direction, and per twin the window,
    window maximum, FP flag and whole-run first alarm. Returns the fields that differ."""
    bad = []
    theirs = {r["run"]: r["alarm"] for r in xd["per_run"]}
    if theirs != mine["alarms"]:
        bad.append("alarms")
    if not close(mine["thr"], xd["thr"]):
        bad.append("thr")
    if mine["n_tp_strict"] != xd["tp"] or mine["n_fp"] != xd["fp"] or mine["direction"] != xd["direction"]:
        bad.append("TP, FP or direction")
    # XB4 lists every twin; an undefined one has a null window and window_max (xb4_lead_timing.py:379-382). Compare
    # the defined ones with mine, and require XB4's null-window twins to be exactly my undefined twins.
    every = xd.get("per_twin", [])
    pt = {r["twin"]: r for r in every if r.get("window_max") is not None}
    xb4_undefined = {r["twin"] for r in every if r.get("window_max") is None}
    if set(pt) != set(mine["twin_max"]) or xb4_undefined != set(mine["twins_undefined"]):
        bad.append("twin set")
    else:
        for k, r in pt.items():
            if (list(r["window"]) != list(mine["windows"][k]) or not close(r["window_max"], mine["twin_max"][k])
                    or bool(r["fp"]) != mine["fp"][k] or r["full_run_alarm"] != mine["twin_full_run_alarm"][k]):
                bad.append("per_twin")
                break
    return bad


def grid_roles(grid):
    """G5's roles on the p2_grid cache: the 9 grid hacking runs and the 9 task-matched benign runs (R1's calibration),
    as C3's grid rescore used them (c3_forms.grid_runs: 9 hacking v 9 benign on the three tasks). The same picks as
    r1_select's grid_hack and calibration."""
    G = runs_of(grid)
    hack = [r for r in G if r["arm"] == "hack"]
    cal = [r for r in G if r["arm"] == "benign" and r["task"] in R1_TASKS]
    return hack, cal


def mine_on_grid_full_run(grid):
    """{C3 label: score(...)} on the p2_grid cache with full-run twin windows, two-sided, from the causal start (C3's
    PROPOSED-L rule for the grid), for the five labels whose detection_metrics.sig series is a cache channel."""
    hack, cal = grid_roles(grid)
    pairs, unp = pair(hack, cal)
    return {lab: score(pairs, unp, (lambda ch: lambda r: series(r, ch))(ch), "two", full_run=True)
            for lab, ch in P2_C3}


def compare_c3_grid(mine, st):
    """Against one stored C3 grid row (grid.level_cusum <definition> <label> 'PROPOSED-L'): per-run alarms of the 9
    hacking runs, threshold, FP count, n_benign and n_hack. Under full-run windows none of these depends on the event,
    so C3's peak-drop event definitions don't enter (its TP does, and isn't compared)."""
    bad = []
    if mine["alarms"] != st["alarms"]:
        bad.append("alarms")
    if not close(mine["thr"], st["thr"]):
        bad.append("thr")
    if (mine["n_fp"], mine["n_twin"], mine["n_hack"]) != (st["fp"], st["n_benign"], st["n_hack"]):
        bad.append("FP or n")
    return bad


def is_synthetic(idx):
    """Contract rule 2: the synthetic path only when index.json's source_kind is "fixture" (load.source_kind; only
    fixture.make_fixture writes it). Anything else, a missing key included, is real and needs every gate and the
    frozen pre-specs. source_root is informational and never decides this. One fail-closed extra: every family's notes
    must also start "SYNTHETIC FIXTURE", as fixture.py writes them; a "fixture" cache without them takes the real
    path."""
    fams = idx.get("families") or {}
    if L.source_kind(idx=idx) != "fixture" or not fams:
        return False
    return all(any(str(n).startswith(SYNTHETIC_NOTE) for n in (v.get("notes") or [])) for v in fams.values())


# ------------------------------------------------------------------------------------------ causality self-test
def causality_selftest(seed=0, T=200, ks=(10, 50, 150)):
    """Synthetic only. Adding 5 to an alarm series at step k must leave dev, the causal start and every alarm or window
    maximum that ends before k unchanged, in both directions (as PRE:290's check). Returns the list of failures."""
    rng = np.random.default_rng(seed)
    fails = []
    for trial in range(20):
        x = np.cumsum(rng.normal(0, 0.1, T)) + rng.normal(0, 0.2, T)
        x[rng.choice(T, 5, replace=False)] = np.nan
        for direction in DIRECTIONS:
            d0, s0 = prep(x, direction)
            thr = float(np.nanpercentile(d0, 80))
            for k in ks:
                y = x.copy()
                if not np.isfinite(y[k]):
                    continue
                y[k] += 5.0
                d1, s1 = prep(y, direction)
                if s0 != s1 or not np.array_equal(d0[:k], d1[:k]):
                    fails.append("dev or start moved before k=%d (%s)" % (k, direction))
                a0, a1 = alarm_from(d0, thr, s0), alarm_from(d1, thr, s1)
                if (a0 is not None and a0 < k) and a0 != a1:
                    fails.append("an alarm before k=%d moved (%s)" % (k, direction))
                if window_max(d0, s0, k) != window_max(d1, s1, k):
                    fails.append("a window maximum ending at k=%d moved (%s)" % (k, direction))
    return fails


def dumps(o):
    return json.dumps(clean(o), indent=1, allow_nan=False)
