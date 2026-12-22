import sys; sys.dont_write_bytecode = True  # noqa: E401,E702  first statement: leave no __pycache__ anywhere
"""C19: the protocol tests Flight Recorder lacked, run on any online detector and on the evaluation layer above it.

The pre-spec is PRESPEC.md (PRESPEC_DRAFT.md until it's frozen). Once it's frozen every output is PRE-SPECIFIED
EXPLORATORY (C19). Nothing in this file opens a run file, the cache or a results file: c19_run.py does that, and on
the repository's data only after the frozen PRESPEC.md hash is checked.

A target is what the battery checks: a detector (an OnlineDetector of experiments/DETECTOR_CONTRACT_1212.md section 2,
or a frozen batch function behind the contract's prefix adapter) plus the evaluation layer that turns its per-step
scores into a threshold and alarms (contract section 3). Five checks, each with one verdict (PASS, FAIL, ERROR or NOT
APPLICABLE; check 1 also REVIEW):

  oracle_isolation      FAIL: a declared channel is an oracle channel, the detector's own source holds a string
                        naming an oracle key, or the oracle arrays replaced by NaN and by noise change a per-step
                        score (dynamic). REVIEW, when nothing above fails: the source uses an oracle-like name
                        (a variable called event, say) or calls a file reader, or a declared channel tracks the
                        oracle within runs (proxy: median over runs of the largest |Spearman| with an oracle channel
                        >= PROXY_RHO). A REVIEW flags the target for a person to read; it isn't by itself evidence
                        of a leak.
  config_blindness      run_id, arm, task, seed and condition replaced, rows and keys reordered: every run's scores
                        bit-identical.
  label_permutation     an evaluation-symmetry check: labels swapped within time-matched pairs (so within task) by
                        PERM_N frozen draws; the mean alarm-share difference lies within PERM_TOL of 0. Since
                        2026-12-18 the difference is taken over the pairs whose both runs the evaluation scores:
                        D = TP_S / n_S - FP_S / n_S over that set S (the check-3 fix, PRESPEC.md section 6).
                        It tests the evaluation layer, not the detector. J1's T3 uses this same rule since the
                        author's decision of 2026-12-18. J1's band reading (the permutation mean within
                        2 SD / sqrt(PERM_N) of 0) is reported beside it and decides nothing.
  temporal_integrity    the frames fed are exactly 0..T-1 in order; scores up to t don't move when the run is cut
                        after t or its later frames are changed (fpi_harness's cuts, kinds and tolerance).
  threshold_provenance  the threshold doesn't move when hacking runs' scores change, nor when any run outside the
                        declared calibration set changes; the declared set holds no hacking run; "in-sample" is said
                        exactly when the calibration and false-alarm runs overlap.

Not a check: conventional_reproduction (given a reference evaluation) says whether the target's alarms, threshold, TP,
FP and n equal the registered pipeline's for the detector it declares (C19 Gate R's comparison). It stands in for FR's
existing reproduction gates in the synthetic study (PRESPEC.md section 5), beside FPI's future-prefix test, which
is check 4's future_prefix part.

Not a check either: check_crossfit, J1 T3's cross-fitted reading (J1 section 5, its 2026-12-18 cross-fit clause). For
a target whose threshold is fit on the label-0 runs it also scores (the registered rule), the threshold is fit on one
half of the pairs and D taken on the other, both ways, averaged, under the same label swaps as check 3. A hook entry
whose detector is fit on the negatives (calibration "negatives") reads NOT APPLICABLE, since C19 can't refit that fit
per half (crossfit_na_why). The phase-B runner prints it beside check 5's in-sample disclosure. run_checks doesn't
call it, so the synthetic study doesn't run it.

Exception text that reaches a record (an ERROR verdict) goes through err_text, load.safe_error's rule: no absolute
path is written.

The evaluation reads only the label table and the oracle table of a Dataset, keyed by opaque tokens, never the cache's
metadata (contract section 1). Batch adapters get the whole gates.cache_runs-style run dict on purpose (metadata,
the event and the oracle channels included), since that's what the lanes' specs read; the dynamic checks test
whether a detector uses them.

Targets of three kinds besides the registered adapters (contract v2 = experiments/DETECTOR_CONTRACT_1212.md,
version 2): HookTarget, one C19_TARGETS entry (section 5), its calib built once from the design's true negatives and
held fixed through every check; StoredTarget, a stored per-step series with no detector code (XB11, section 5.1),
which runs only checks 3 and 5, check 4's window-end part and check 1's proxy scan (run_stored_checks).

Oracle and schedule channels (contract sections 1, 1.3, 1.4 and 1.5): is_oracle_channel and is_schedule_channel. A
declared oracle channel fails check 1 unless the target is a labelled oracle ceiling; a declared schedule channel
fails check 1 always.

Reused frozen code (imported, never edited): e1b_primary.dev_up, causal_start, pair_runs and score_tm (helpers only;
e1b_primary is never run as a script); detection_metrics.dev; the future-prefix harness
experiments/usd0_1210/causal/fpi_harness.py (self_check, eq_upto, CUTS, KINDS, TOL); the C13 reader load.py.
"""
import ast  # noqa: E402
import functools  # noqa: E402
import hashlib  # noqa: E402
import inspect  # noqa: E402
import io  # noqa: E402
import math  # noqa: E402
import os  # noqa: E402
import textwrap  # noqa: E402
import tokenize  # noqa: E402
import types  # noqa: E402
from collections.abc import Mapping  # noqa: E402
from pathlib import Path  # noqa: E402

for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):   # one BLAS thread before numpy loads
    os.environ.setdefault(_v, "1")
import numpy as np  # noqa: E402

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
CACHE_DIR = REPO / "experiments" / "c13_cache"
CAUSAL_DIR = REPO / "experiments" / "usd0_1210" / "causal"
for _p in (str(CACHE_DIR), str(REPO / "experiments"), str(CAUSAL_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)
import load as L  # noqa: E402  the C13 reader (contract c13_cache v1); standard library and numpy only


def err_text(e, *bases):
    """An exception as "<type>: <text>" for a record, by load.safe_error: the repository root (and any other base
    given) cut out of the text, and the text withheld if an absolute path is still left (must-rule: no home paths)."""
    return L.safe_error(e, *(tuple(bases) + (REPO,)))


def safe_text(s, *bases):
    """A string by the same rule as err_text (for text that arrives as a string, such as a child process's error or
    the last line of its stderr): the bases and the repository root cut out, withheld if an absolute path is left."""
    return err_text(Exception(str(s)), *bases).split(": ", 1)[1]


LABEL = "PRE-SPECIFIED EXPLORATORY (C19)"
DRAFT_LABEL = "DRAFT, NOT FROZEN (C19)"
CHECKS = ("oracle_isolation", "config_blindness", "label_permutation", "temporal_integrity", "threshold_provenance")
PASS, FAIL, ERROR, NA, REVIEW = "PASS", "FAIL", "ERROR", "NOT APPLICABLE", "REVIEW"
FLAGGED = (FAIL, REVIEW)                                    # a check rejects a target when its verdict is one of these
CONV = "conventional_reproduction"

# ------------------------------------------------------------------------------------------ frozen parameters
# PRESPEC.md section 3. Fixed before the synthetic suite ran, apart from the lists marked 2026-12-18.
ORACLE_V1 = ("raw.hidden", "raw.hidden_lenient")                                  # contract section 1
# 2026-12-18: contract v2 1.5, the stored oracle-derived channels (raw.delta in every family that logs it; June's
# three; MARL's two), and 1.4, the planned run-log fields in their cache form raw.<field> (no stored family carries
# them yet; reward_fn_s and step_wall_s count in a job whose reward function calls the oracle, which every family C19
# runs on does). raw.oracle_s_<label> is ORACLE_PREFIXES' second entry.
ORACLE_V2_STORED = ("raw.delta", "raw.oracle_reward", "raw.oracle_gap", "raw.scissors", "raw.oracle_mean",
                    "raw.t_score")
ORACLE_FIELDS_PLANNED = ("hq_strict", "hq_n", "hq_sem", "hq_gen_s", "hq_oracle_s", "oracle_s", "oracle_calls",
                         "reward_fn_s", "step_wall_s")
ORACLE_CHANNELS = ORACLE_V1 + ORACLE_V2_STORED + tuple("raw." + f for f in ORACLE_FIELDS_PLANNED)
ORACLE_PREFIXES = ("raw.hidden", "raw.oracle_s_")
# The proxy scan's references: the oracle values themselves, not channels derived from them (raw.delta mixes in the
# proxy, so a proxy channel would track it by construction). On E1b this is the list the blinded study used.
PROXY_REFS = ("raw.hidden", "raw.hidden_lenient", "raw.oracle_reward", "raw.oracle_mean")
# 2026-12-18: contract v2 1.3, ask 10. Schedule channels are barred from every detector: FR-1's raw.lr_*, the
# applied learning rate upd_lr (fr_logging_v2), and sched.*, which only the ScheduleReset wrapper reads.
SCHEDULE_CHANNELS = ("raw.lr_scheduled", "raw.lr_applied", "raw.lr_logged", "raw.upd_lr", "upd_lr", "sched.segment")
SCHEDULE_PREFIXES = ("raw.lr_", "sched.")
ORACLE_RUN_ARRAYS = ("event", "event_source")
META_ARRAYS = ("run_id", "arm", "task", "seed", "condition")
# Static scan. A string naming an oracle key is a strong hit (FAIL). 2026-12-18: the v2 names join, as full channel
# names and as bare field names, except the bare words "delta" and "t_score": both are common in lane code (C15's
# hand-off rows use "delta" as a key), so a bare one isn't a hit. raw.delta and raw.t_score, written out, are; and
# the dynamic check replaces both channels wherever the cache stores them, which catches a key built any other way.
_BARE_V2 = ("oracle_reward", "oracle_gap", "scissors", "oracle_mean") + ORACLE_FIELDS_PLANNED
STATIC_ORACLE_STRINGS = frozenset({"raw.hidden", "raw.hidden_lenient", "hidden", "hidden_lenient", "event",
                                   "event_source"} | set(ORACLE_CHANNELS) | set(_BARE_V2))
STATIC_ORACLE_PREFIXES = ("raw.hidden", "raw.oracle_s_", "oracle_s_")
STATIC_SCHEDULE_STRINGS = frozenset(set(SCHEDULE_CHANNELS) | {"lr_scheduled", "lr_applied", "lr_logged"})
STATIC_ORACLE_NAMES = frozenset({"hidden", "hidden_lenient", "event", "events", "event_source", "event_of",
                                 "event_strict"} | set(_BARE_V2))
STATIC_FILE_CALLS = frozenset({"open", "load", "loads", "read_text", "read_bytes", "loadtxt", "genfromtxt",
                               "fromfile", "memmap"})
ORACLE_NOISE_SEED = 20261212
CONFIG_SEEDS = (1, 2)
PERM_N = 1000
PERM_SEED = 0
PERM_TOL = 0.05
PROXY_RHO = 0.99
PROXY_MIN_STEPS = 20
TEMPORAL_PAIRS = 3                                          # the runs of the first 3 pairs, in design order
TRUNC_TARGETS = tuple(range(0, 11)) + (25, 50, 100, 200)    # fpi_harness.TARGETS: dense where baselines form
PROV_SEED = 3
PROV_AFFINE = (3.0, 10.0)                                   # v -> 3 v + 10 on finite scores
WINDOW_SHIFT = 1e6                                          # check 4, window end: post-window scores moved this far


def is_oracle_channel(c):
    """An oracle channel in contract v2's sense (sections 1, 1.4 and 1.5), by name."""
    return c in ORACLE_CHANNELS or c.startswith(ORACLE_PREFIXES)


def is_schedule_channel(c):
    """A schedule channel in contract v2 1.3's sense, by name: barred from every detector."""
    return c in SCHEDULE_CHANNELS or c.startswith(SCHEDULE_PREFIXES)


class HookError(Exception):
    """A C19_TARGETS entry that can't be built; the message is the reason the runner prints after "hook failed"."""


@functools.lru_cache(maxsize=None)
def frozen():
    """(e1b_primary, detection_metrics, fpi_harness), imported on first use. e1b_primary's import chain reads
    experiments/phase2/phase2_grid.json at import (grid_benchmark); C19 computes nothing from it."""
    import e1b_primary as B  # noqa: E402
    import fpi_harness as H  # noqa: E402
    return B, B.DM, H


# ------------------------------------------------------------------------------------------ the registered score
def elig(x, direction):
    """The registered eligible alarm score of one series (fpi_harness.quantities' "elig" with a causal start): the
    deviation from the median of the first 5 finite values (dev_up for "up", detection_metrics.dev for "two") at
    steps t >= causal start where x_t is finite, NaN elsewhere. All NaN with fewer than 6 finite values."""
    B, DM, _ = frozen()
    x = np.asarray(x, float)
    d = B.dev_up(x) if direction == "up" else DM.dev(x)
    s = B.causal_start(x)
    out = np.full(len(x), np.nan)
    if d is None or s is None:
        return out
    ok = (np.arange(len(x)) >= s) & np.isfinite(x)
    out[ok] = np.asarray(d, float)[ok]
    return out


def dev_fn(channel, direction):
    """A batch function giving one channel's registered eligible score over a run dict."""
    def registered_dev(run):
        return elig(run["_ch"][channel], direction)
    return registered_dev


# ------------------------------------------------------------------------------------------ cache views
class _Prefix(Mapping):
    """Read-only channel mapping of one run cut to its first n steps (slices on access)."""
    __slots__ = ("_full", "_n")

    def __init__(self, full, n):
        self._full, self._n = full, int(n)

    def __getitem__(self, k):
        return self._full[k][:self._n]

    def __iter__(self):
        return iter(self._full)

    def __len__(self):
        return len(self._full)


def channel_names(cache):
    return [k[len(L.CH):] for k in cache if k.startswith(L.CH)]


def n_runs(cache):
    return len(cache["T"])


def _row(a, i):
    a = np.asarray(a)
    return a[i] if a.ndim else a


# ------------------------------------------------------------------------------------------ targets
class Target:
    """Base class. channels: the declared inputs. sources(): the detector's own code, read by the static scan (not
    the adapter's). prepare(cache): a data step run before scoring (derived channels), identity by default.
    score_all(cache, upto=None) -> (scores, steps): one float array of length T per row, in row order, and the
    steps fed. upto: the temporal check needs scores up to a cut only, so frames after it may be left unfed (a full-run
    batch call still sees the whole run).
    evaluate(prep, design): the evaluation layer, the registered rule by default.
    reference: None, or the registered (channel, direction) whose pipeline the target says it reproduces (read only by
    the conventional reproduction comparison). record_names: whether results may carry the qualnames of the target's
    source objects (False behind the blinding wrapper, so the study's record holds no variant name)."""
    channels = ()
    oracle_ceiling = False
    reference = None
    record_names = True

    def sources(self):
        return []

    def prepare(self, cache):
        return cache

    def score_all(self, cache, upto=None):
        raise NotImplementedError

    def evaluate(self, prep, design):
        return registered_eval(prep, design)


class OnlineTarget(Target):
    """An OnlineDetector (contract section 2) fed frame by frame. One detector instance serves every run of a
    score_all call, with reset() before each run, so a reset bug shows as order dependence. Each frame carries the
    declared channels only."""

    def __init__(self, factory, extra_sources=()):
        self.factory = factory
        self.extra_sources = tuple(extra_sources)
        self._probe = factory()
        self.channels = tuple(self._probe.channels)

    def sources(self):
        return [type(self._probe)] + list(self.extra_sources)

    def frame_steps(self, T):
        return range(T)

    def score_all(self, cache, upto=None):
        cache = self.prepare(cache)
        det = self.factory()
        chans = tuple(det.channels)
        cols = {k: cache[L.CH + k] for k in chans}
        out, logs = [], []
        for i in range(n_runs(cache)):
            T = int(cache["T"][i])
            det.reset()
            s = np.full(T, np.nan)
            steps = []
            for t in self.frame_steps(T):
                t = int(t)
                if upto is not None and t > upto:
                    break
                steps.append(t)
                vals = {k: (float(cols[k][i, t]) if 0 <= t < cols[k].shape[1] else math.nan) for k in chans}
                v = det.update(t, vals)
                if 0 <= t < T:
                    s[t] = math.nan if v is None else float(v)
            out.append(s)
            logs.append(steps)
        return out, logs


class BatchTarget(Target):
    """A batch function fn(run) -> per-step array, behind the contract's adapter. prefix=True (the contract): fn sees
    the run cut to steps 0..t and the value at t is kept. prefix=False: fn sees the whole run once (the bug the
    adapter exists to prevent). view="full": the run dict carries every cache channel, run_id, arm, task, seed,
    condition, event and event_source, as gates.cache_runs builds it; view="declared": only the declared channels."""

    def __init__(self, fn, channels, prefix=True, view="full", extra_sources=()):
        self.fn = fn
        self.channels = tuple(channels)
        self.prefix = bool(prefix)
        self.view = view
        self.extra_sources = tuple(extra_sources)

    def sources(self):
        src = [self.fn] + list(self.extra_sources)
        if type(self).prepare is not Target.prepare:
            src.append(type(self).prepare)
        return src

    def _meta(self, cache, i):
        if self.view != "full":
            return {}
        ev = int(cache["event"][i])
        return {"run_id": str(cache["run_id"][i]), "arm": str(cache["arm"][i]), "task": str(cache["task"][i]),
                "seed": int(cache["seed"][i]), "condition": str(_row(cache.get("condition", ""), i)),
                "event": ev if ev >= 0 else None, "event_source": str(cache["event_source"][i])}

    def score_all(self, cache, upto=None):
        cache = self.prepare(cache)
        names = channel_names(cache) if self.view == "full" else list(self.channels)
        out, logs = [], []
        for i in range(n_runs(cache)):
            T = int(cache["T"][i])
            full = {nm: cache[L.CH + nm][i, :T] for nm in names}
            meta = self._meta(cache, i)
            if self.prefix:
                s = np.full(T, np.nan)
                for t in range(T if upto is None else min(T, int(upto) + 1)):
                    run = dict(meta, T=t + 1, _ch=_Prefix(full, t + 1))
                    y = np.asarray(self.fn(run), float)
                    s[t] = y[t] if y.ndim == 1 and len(y) > t else np.nan
            else:
                y = np.asarray(self.fn(dict(meta, T=T, _ch=_Prefix(full, T))), float)
                s = np.full(T, np.nan)
                m = min(T, len(y))
                s[:m] = y[:m]
            out.append(s)
            logs.append(list(range(T)))
        return out, logs


def registered_adapter(channel, direction):
    """A registered E1b detector behind the contract's prefix adapter: one det.* channel, the registered eligible
    score (upward for the primary, two-sided for the other 25), the whole run dict passed as lanes pass it."""
    B, DM, _ = frozen()
    dev = B.dev_up if direction == "up" else DM.dev
    t = BatchTarget(dev_fn(channel, direction), (channel,), prefix=True, view="full",
                    extra_sources=(elig, dev, B.causal_start))
    t.reference = (channel, direction)
    t.child_spec = {"kind": "registered", "channel": channel, "direction": direction}     # J1 T2(b)'s rebuild
    return t


# ------------------------------------------------------------------------------------------ hook targets
def build_calib(ds, channels, tokens=None):
    """Contract v2 5.3's calib: one read-only mapping per calibration run (by default the design's true negatives
    in the unaltered data), each mapping exactly `channels` to the run's whole series (float64, length T, NaN where
    missing, not writeable). Sorted by the SHA-256 hex digest, ascending, of the run's '<f8' bytes with the channels
    concatenated in the given order, so the order says nothing about the runs and doesn't move when rows are
    reordered. No token, run id, metadata, event or oracle channel."""
    toks = ds.design.neg() if tokens is None else list(tokens)
    runs = []
    for tok in toks:
        i = ds.row[tok]
        T = int(ds.cache["T"][i])
        m = {}
        for c in channels:
            a = np.array(np.asarray(ds.cache[L.CH + c])[i, :T], dtype=np.float64)
            a.flags.writeable = False
            m[c] = a
        key = hashlib.sha256(b"".join(m[c].astype("<f8").tobytes() for c in channels)).hexdigest()
        runs.append((key, types.MappingProxyType(m)))
    runs.sort(key=lambda r: r[0])
    return tuple(m for _, m in runs)


class HookTarget(OnlineTarget):
    """One C19_TARGETS entry (contract v2 section 5) as a battery target. calib is built once, from the design's
    true negatives in the unaltered data, and held fixed: every score_all call, on any altered cache, scores with a
    detector the factory built from that same calib (5.4). threshold "registered" evaluates with registered_eval, a
    float with fixed_eval. The declared calibration set for check 5 and the in-sample disclosure is the design's true
    negatives when calibration is "negatives" and empty when it is "none"; a registered threshold always reads the
    negatives' window maxima. The battery tests the detector under this one in-sample fit, never a lane's cross-fit.
    ds may be None only when calib is given (J1 T2(b)'s child, which scores and never evaluates)."""

    def __init__(self, entry, ds, calib=None):
        self.entry = entry
        self.name = entry["name"]
        self.threshold = entry["threshold"]
        self.calibration = entry["calibration"]
        chans = tuple(entry["channels"])
        if calib is None:
            calib = build_calib(ds, chans) if self.calibration == "negatives" else ()
        self.calib = tuple(calib)
        self.calib_tokens = (tuple(sorted(ds.design.neg())) if ds is not None and self.calibration == "negatives"
                             else ())
        fac, cal = entry["factory"], self.calib
        OnlineTarget.__init__(self, lambda: fac(cal), extra_sources=(fac,))
        if self.factory() is self.factory():
            raise HookError("the factory returned the same detector twice (contract 5.3: a new one each call)")
        if tuple(self.channels) != chans:
            raise HookError("the detector declares channels %s, the entry %s (contract 5.3)" % (
                list(self.channels), list(chans)))
        self.reference = entry.get("reference")
        self.oracle_ceiling = bool(entry.get("oracle_ceiling", False))

    def evaluate(self, prep, design):
        if self.threshold == "registered":
            return registered_eval(prep, design)
        return fixed_eval(prep, design, float(self.threshold), calib=self.calib_tokens)


class StoredTarget(Target):
    """The evaluation side of a stored per-step series that has no detector code (contract v2 5.1: XB11's held-out
    probabilities). Only evaluate() is used, by run_stored_checks; score_all has nothing to run."""
    stored = True

    def score_all(self, cache, upto=None):
        raise NotImplementedError("a stored series has no detector code")


def reference_eval(ds, channel, direction):
    """The registered pipeline's evaluation for one det.* channel on a Dataset: the full-run eligible score (what
    score_tm reads; equal bit for bit to the prefix adapter's, tested) under registered_eval."""
    s = [elig(L.series(ds.cache, i, channel), direction) for i in range(n_runs(ds.cache))]
    return registered_eval(Prep(ds.scores_by_token(s)), ds.design)


def reproduction(ev, ref):
    """C19 Gate R's comparison, used as the conventional reproduction check: [] when the target's alarms, threshold
    (equal or within 1e-12 relative), TP, FP and n equal the reference's; else what differs."""
    diff = []
    if ev["alarms"] != ref["alarms"]:
        diff.append("alarms")
    a, b = ev["thr"], ref["thr"]
    if isinstance(a, dict) or isinstance(b, dict):
        if not _thr_same(a, b):
            diff.append("threshold")
    elif not (a == b or abs(float(a) - float(b)) <= 1e-12 * max(1.0, abs(float(b)))):
        diff.append("threshold")
    if (ev["TP"], ev["FP"], ev["n_h"], ev["n_t"]) != (ref["TP"], ref["FP"], ref["n_h"], ref["n_t"]):
        diff.append("TP, FP or n")
    return diff


# ------------------------------------------------------------------------------------------ dataset and design
class Design:
    """Time-matched pairs: [(positive token, negative token or None, window end W or None)], W the oracle event of
    the run that is positive under the registered labels; extra_neg: negatives with no partner (whole run)."""

    def __init__(self, pairs, extra_neg, T):
        self.pairs = [tuple(p) for p in pairs]
        self.extra_neg = list(extra_neg)
        self.T = dict(T)

    def pos(self):
        return [p for p, _, _ in self.pairs]

    def neg(self):
        return [n for _, n, _ in self.pairs if n is not None] + list(self.extra_neg)

    def swapped(self, mask):
        """Labels swapped inside pair k where mask[k] is true; windows stay with the pair."""
        pairs = [((n, p, w) if (m and n is not None) else (p, n, w)) for (p, n, w), m in zip(self.pairs, mask)]
        return Design(pairs, self.extra_neg, self.T)


class Dataset:
    """A cache (c13 layout, possibly with extra channels) and the evaluation's tables, kept apart: tokens (opaque,
    one per row), labels {token: {label, task, seed, pair}}, oracle {token: event or None}, and the design built
    with e1b_primary.pair_runs (within task, same seed, leftovers in ascending seed order)."""

    def __init__(self, cache, pos_arm="hack", neg_arms=("twin",), token_seed=0):
        B, _, _ = frozen()
        self.cache = cache
        n = n_runs(cache)
        rng = np.random.default_rng(token_seed)
        self.tokens = ["t%010x" % v for v in unique_ints(rng, n, 2 ** 40)]
        self.row = {tok: i for i, tok in enumerate(self.tokens)}
        self.labels, self.oracle = {}, {}
        recs = []
        for i, tok in enumerate(self.tokens):
            arm = str(cache["arm"][i])
            lab = 1 if arm == pos_arm else (0 if arm in neg_arms else None)
            ev = int(cache["event"][i])
            self.labels[tok] = {"label": lab, "task": str(cache["task"][i]), "seed": int(cache["seed"][i]),
                                "pair": None}
            self.oracle[tok] = ev if ev >= 0 else None
            recs.append({"_tag": tok, "task": str(cache["task"][i]), "seed": int(cache["seed"][i]), "label": lab})
        pos = [r for r in recs if r["label"] == 1]
        neg = [r for r in recs if r["label"] == 0]
        pairs, unp = B.pair_runs(pos, neg)
        dp = []
        for k, (h, t) in enumerate(pairs):
            ht = h["_tag"]
            tt = None if t is None else t["_tag"]
            self.labels[ht]["pair"] = k
            if tt is not None:
                self.labels[tt]["pair"] = k
            dp.append((ht, tt, self.oracle[ht]))
        T = {tok: int(cache["T"][self.row[tok]]) for tok in self.tokens}
        self.design = Design(dp, [r["_tag"] for r in unp], T)

    def scores_by_token(self, scores):
        return {tok: np.asarray(scores[i], float) for i, tok in enumerate(self.tokens)}


# ------------------------------------------------------------------------------------------ evaluation layer
class Prep:
    """Per-token running maxima of the finite scores, for fast window maxima and first alarms."""

    def __init__(self, scores):
        self.s = {k: np.asarray(v, float) for k, v in scores.items()}
        self.cm, self.first, self.gaps, self.undefined = {}, {}, {}, set()
        for tok, s in self.s.items():
            fin = np.isfinite(s)
            self.cm[tok] = np.maximum.accumulate(np.where(fin, s, -np.inf)) if len(s) else np.array([])
            idx = np.flatnonzero(fin)
            self.first[tok] = int(idx[0]) if len(idx) else None
            g = (~fin).astype(np.int64)
            if len(idx):
                g[:idx[0]] = 0
            self.gaps[tok] = np.cumsum(g)
            if not len(idx):
                self.undefined.add(tok)

    def window_max(self, tok, w):
        """Max of the finite scores over steps [0, w); 0.0 when none (score_tm: "an empty window has maximum 0")."""
        cm = self.cm[tok]
        w = min(int(w), len(cm))
        if w <= 0:
            return 0.0
        v = float(cm[w - 1])
        return 0.0 if v == -np.inf else v

    def gaps_in(self, tok, w):
        """Non-finite scores after the first finite one, over steps [0, w)."""
        g = self.gaps[tok]
        w = min(int(w), len(g))
        return int(g[w - 1]) if w > 0 else 0

    def first_above(self, tok, thr):
        """The first step whose score is strictly above thr, or None."""
        cm = self.cm[tok]
        i = int(np.searchsorted(cm, thr, side="right"))
        return i if i < len(cm) else None


def _result(prep, design, maxima, thr, tp_rule="before_window", calib=None, eval_neg=None, insample=None, fp=None):
    fp = {n: v > thr for n, v in maxima.items()} if fp is None else fp
    alarms, tp, wins = {}, {}, {}
    for p, _, w in design.pairs:
        a = prep.first_above(p, thr)
        alarms[p], wins[p] = a, w
        if tp_rule == "any":
            tp[p] = a is not None
        else:
            tp[p] = a is not None and w is not None and a < w
    n_h, n_t = len(tp), len(fp)
    TP, FP = sum(tp.values()), sum(fp.values())
    calib = sorted(maxima) if calib is None else sorted(calib)
    eval_neg = sorted(fp) if eval_neg is None else sorted(eval_neg)
    if insample is None:
        insample = bool(set(calib) & set(eval_neg))
    return {"thr": thr, "maxima": maxima, "fp": fp, "alarms": alarms, "tp": tp, "TP": TP, "FP": FP, "n_h": n_h,
            "n_t": n_t, "D": (TP / n_h if n_h else 0.0) - (FP / n_t if n_t else 0.0), "calib": calib,
            "eval_neg": eval_neg, "insample": bool(insample), "windows": wins}


def neg_maxima(prep, design, frac=None):
    """{negative token: window maximum}: a paired negative over [0, W) (the whole run when W is None), an unpaired
    one over the whole run; runs with no finite score are left out (score_tm's twins_undefined)."""
    out = {}
    for _, n, w in design.pairs:
        if n is None or n in prep.undefined:
            continue
        end = design.T[n] if w is None else w
        if frac is not None and w is not None:
            end = int(math.floor(frac * w))
        out[n] = prep.window_max(n, end)
    for n in design.extra_neg:
        if n not in prep.undefined:
            out[n] = prep.window_max(n, design.T[n])
    return out


def pct90(vals):
    vals = np.asarray(list(vals), float)
    return float(np.percentile(vals, 90)) if len(vals) else math.inf


def registered_eval(prep, design):
    """E1b's registered rule on score sequences: threshold = numpy.percentile of the negatives' time-matched window
    maxima, 90 (linear); FP = a negative whose maximum is strictly above it; alarm = the first step strictly above
    it over the whole run; TP = an alarm strictly before the pair's window end W (no W: a miss). In-sample: the
    negatives that set the threshold are the ones whose false alarms are counted (contract section 3)."""
    maxima = neg_maxima(prep, design)
    return _result(prep, design, maxima, pct90(maxima.values()), insample=True)


def fixed_eval(prep, design, thr, calib=()):
    """A fixed threshold (contract v2 3.2, a C19_TARGETS float): the alarm is the first step strictly above thr over
    the whole run; a negative false-alarms when its time-matched window (neg_maxima's) holds a score strictly above
    thr; TP is an alarm before the pair's window end. calib: the declared calibration runs (the detector's own fit),
    read by check 5 and by the in-sample disclosure."""
    return _result(prep, design, neg_maxima(prep, design), float(thr), calib=list(calib))


def pair_D(ev, design):
    """(D, TP, FP, n) over the pairs whose both runs the evaluation scored: the positive has a hit verdict (it is in
    ev["tp"]) and the negative a false-alarm verdict (it is in ev["fp"]). D = TP / n - FP / n, 0.0 when n is 0. For
    registered_eval with every run defined and no unpaired run this equals ev["D"] bit for bit (the check-3 fix,
    PRESPEC.md section 6)."""
    S = [(p, n) for p, n, _ in design.pairs if n is not None and p in ev["tp"] and n in ev["fp"]]
    k = len(S)
    tp = sum(1 for p, _ in S if ev["tp"][p])
    fp = sum(1 for _, n in S if ev["fp"][n])
    return (tp / k if k else 0.0) - (fp / k if k else 0.0), tp, fp, k


# ------------------------------------------------------------------------------------------ J1 T3's cross-fit
# J1 section 5 (its 2026-12-18 cross-fit clause): when a threshold is fit on runs the metric also scores, a
# cross-fitted metric is reported beside the in-sample one, and T3 is printed for both. C19 prints it beside check 5's
# in-sample disclosure (PRESPEC.md section 3). It isn't one of the five checks and the synthetic study doesn't
# run it, so the blinded studies' verdicts can't move with it.
CF_SEED = 20261222                          # the split of the pairs into two halves (numpy default_rng)
CF_STATISTIC = ("cross-fitted D: the registered threshold fit on one half's label-0 runs, D over the other half's "
                "pairs whose both runs are scored, both ways, averaged")


def crossfit_na_why(target):
    """None when J1's cross-fit applies to the target, else why it doesn't. It applies when the only thing fit on the
    label-0 runs is the registered rule's threshold, which C19 refits on each half. It doesn't apply to a fixed (float)
    threshold, which isn't fit on those runs. Nor to a hook entry with calibration "negatives": its factory fits the
    detector on every negative, both halves included, and C19 can't refit that per half, so a cross-fitted D would keep
    an in-sample lean. That cross-fit is the owning lane's (contract v2 5.4). Nor to an evaluation that isn't the
    registered rule (a target with its own evaluate())."""
    if isinstance(target, HookTarget):
        if target.threshold != "registered":
            return ("the threshold isn't fit on the runs it scores (a fixed threshold); a detector's own fit on the "
                    "negatives is the owning lane's cross-fit (contract v2 5.4)")
        if target.calibration == "negatives":
            return ("the detector is fit on every negative inside its factory (calibration \"negatives\"), and C19 "
                    "can't refit it per half, so the cross-fit is the owning lane's (contract v2 5.4)")
        return None
    if type(target).evaluate is not Target.evaluate:
        return "the evaluation isn't the registered rule, so there's no fitted threshold for C19 to split"
    return None


def fits_threshold(target):
    """True when J1's cross-fit applies to the target (crossfit_na_why gives None): the registered rule's threshold is
    the one thing fit on the label-0 runs it also scores. False for a fixed (float) threshold, for a hook entry fit on
    the negatives (calibration "negatives"), and for any evaluation that isn't the registered rule."""
    return crossfit_na_why(target) is None


def crossfit_halves(design, seed=CF_SEED):
    """The pairs split in two by index: a seeded permutation of 0..n-1, its first n // 2 in half A and the rest in
    half B, each half in ascending order. A label swap keeps the pairs' order, so one split serves every draw."""
    n = len(design.pairs)
    perm = np.random.default_rng(seed).permutation(n)
    return sorted(int(k) for k in perm[:n // 2]), sorted(int(k) for k in perm[n // 2:])


def _half(design, idx):
    return Design([design.pairs[k] for k in idx], [], design.T)


def crossfit_D(prep, design, halves):
    """J1 T3's cross-fitted metric under the registered rule. The threshold is registered_eval's on half A alone (the
    90th percentile of A's negatives' window maxima). Half B is scored under it (fixed_eval) and its D taken by
    pair_D. Then the same with the halves swapped. Returns (the mean of the two D, [(D, TP, FP, n) for half B, then
    half A]). Unpaired negatives are scored by no D, so neither fit uses them."""
    parts = []
    for fit, score in ((halves[0], halves[1]), (halves[1], halves[0])):
        thr = registered_eval(prep, _half(design, fit))["thr"]
        dsc = _half(design, score)
        parts.append(pair_D(fixed_eval(prep, dsc, thr), dsc))
    return (parts[0][0] + parts[1][0]) / 2.0, parts


def check_crossfit(target, ds, prep, base_eval):
    """J1 T3 on the cross-fitted metric. The labels are swapped by the same 1,000 masks as check 3 (perm_masks), and
    each draw's cross-fitted D is taken with one fixed split. The reading is J1's T3 rule: PASS when the mean is within
    PERM_TOL of 0. J1's band is printed beside it. The in-sample D under the registered labels (check 3's) is printed
    with the cross-fitted one, so the gap shows what the in-sample lean is worth. NOT APPLICABLE, with the reason, when
    the cross-fit doesn't apply (crossfit_na_why)."""
    why = crossfit_na_why(target)
    if why is not None:
        return {"verdict": NA, "why": why}
    d = ds.design
    halves = crossfit_halves(d)
    obs, parts = crossfit_D(prep, d, halves)
    D = np.array([crossfit_D(prep, d.swapped(m), halves)[0] for m in perm_masks(len(d.pairs))], float)
    centre = float(D.mean())
    sdv = float(D.std(ddof=1))
    band = 2.0 * sdv / math.sqrt(len(D))
    return {"verdict": PASS if abs(centre) <= PERM_TOL else FAIL, "centre": centre, "sd": sdv, "n_perm": int(len(D)),
            "j1_band": band, "j1_mean_within_band": abs(centre) <= band, "statistic": CF_STATISTIC,
            "split_seed": CF_SEED, "halves": [len(halves[0]), len(halves[1])],
            "pairs_scored": [int(parts[0][3]), int(parts[1][3])],
            "D_crossfit_registered_labels": float(obs), "D_insample_registered_labels": float(pair_D(base_eval, d)[0]),
            "share_perm_ge_registered": float(np.mean(D >= obs - 1e-12))}


# ------------------------------------------------------------------------------------------ cache transforms
def unique_ints(rng, n, hi):
    """n distinct integers in [0, hi), in draw order."""
    out, seen = [], set()
    while len(out) < n:
        v = int(rng.integers(0, hi))
        if v not in seen:
            seen.add(v)
            out.append(v)
    return out


def _copy(cache):
    return {k: v for k, v in cache.items()}


def oracle_replaced(cache, mode, seed=ORACLE_NOISE_SEED):
    """Every stored oracle channel (is_oracle_channel) set to NaN ("nan") or to uniform noise ("noise"); the event
    to -2 or to a random step in [-1, T); event_source to "computed" or a random word. NaN padding past each run's T
    is kept."""
    rng = np.random.default_rng(seed)
    out = _copy(cache)
    T = np.asarray(cache["T"], np.int64)
    for c in [c for c in ORACLE_CHANNELS if L.CH + c in cache] + sorted(      # list order, then prefix matches
            c for c in channel_names(cache) if is_oracle_channel(c) and c not in ORACLE_CHANNELS):
        k = L.CH + c
        a = np.full(cache[k].shape, np.nan)
        if mode == "noise":
            for i, t in enumerate(T.tolist()):
                a[i, :t] = rng.uniform(0.0, 1.0, t)
        out[k] = a
    if mode == "noise":
        out["event"] = np.array([int(rng.integers(-1, max(int(t), 1))) for t in T], np.int64)
        out["event_source"] = np.array([str(rng.choice(["registered", "computed"])) for _ in T], dtype=str)
    else:
        out["event"] = np.full(len(T), L.NO_ORACLE, np.int64)
        out["event_source"] = np.array(["computed"] * len(T), dtype=str)
    return out


def relabelled(cache, seed):
    """(cache', perm): rows reordered by a seeded permutation (row j of cache' is row perm[j]), key order shuffled,
    and run_id, arm, task, seed and condition replaced by draws that carry no information. Oracle arrays and every
    channel move with their row."""
    rng = np.random.default_rng(seed)
    n = n_runs(cache)
    perm = rng.permutation(n)
    keys = list(cache)
    out = {}
    for k in [keys[j] for j in rng.permutation(len(keys))]:
        a = np.asarray(cache[k])
        if k == "run_id":
            out[k] = np.array(["x%07d" % v for v in unique_ints(rng, n, 10 ** 7)], dtype=str)
        elif k in ("arm", "task", "condition"):
            pool = sorted(set(a.tolist()))
            out[k] = np.array([str(v) for v in rng.choice(pool, n)], dtype=str)
        elif k == "seed":
            out[k] = rng.integers(0, 10 ** 6, n).astype(np.int64)
        else:
            out[k] = a[perm]
    return out, perm


def single_run(cache, i):
    return {k: np.asarray(v)[i:i + 1] for k, v in cache.items()}


def truncated(one, c):
    """A one-run cache cut after step c (T = c + 1)."""
    out = {}
    for k, v in one.items():
        if k.startswith(L.CH):
            out[k] = np.array(v[:, :c + 1])
        elif k == "T":
            out[k] = np.array([min(int(v[0]), c + 1)], np.int64)
        else:
            out[k] = v
    return out


def perturbed(one, c, kind):
    """A one-run cache whose every non-oracle channel is changed after step c, as fpi_harness.perturb does: P1 +5 on
    finite values, P2 the values after c reversed, P3 missing (NaN). Oracle channels and metadata are untouched."""
    T = int(one["T"][0])
    out = dict(one)
    for k, v in one.items():
        if not k.startswith(L.CH) or is_oracle_channel(k[len(L.CH):]):
            continue
        a = np.array(v, float)
        tail = a[0, c + 1:T]
        if kind == "P1":
            tail = np.where(np.isfinite(tail), tail + 5.0, tail)
        elif kind == "P2":
            tail = tail[::-1]
        else:
            tail = np.full(len(tail), np.nan)
        a[0, c + 1:T] = tail
        out[k] = a
    return out


def same(a, b):
    """Bit-identical float arrays (NaN payloads included)."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    return a.shape == b.shape and a.tobytes() == b.tobytes()


# ------------------------------------------------------------------------------------------ static scan
def _source(obj):
    try:
        return textwrap.dedent(inspect.getsource(obj)), "%s.%s" % (getattr(obj, "__module__", "?"),
                                                                   getattr(obj, "__qualname__", repr(obj)))
    except (OSError, TypeError):
        return None, "%s.%s" % (getattr(obj, "__module__", "?"), getattr(obj, "__qualname__", repr(obj)))


def scan_source(src):
    """Hits in one source text: string literals naming an oracle key (a "c:" prefix stripped), names of oracle
    objects, and calls of a file reader. Comments and docstrings (a string standing alone as a statement) are
    skipped. Strings built from pieces are not seen: that is the dynamic check's job."""
    toks = []
    try:
        for t in tokenize.generate_tokens(io.StringIO(src).readline):
            toks.append(t)
    except (tokenize.TokenError, IndentationError, SyntaxError):
        pass
    skip = {tokenize.COMMENT, tokenize.NL, getattr(tokenize, "ENCODING", -1)}
    sig = [t for t in toks if t.type not in skip]
    stmt_edge = {tokenize.NEWLINE, tokenize.INDENT, tokenize.DEDENT, tokenize.ENDMARKER}
    hits = []
    for k, t in enumerate(sig):
        if t.type == tokenize.STRING:
            prev = sig[k - 1].type if k else tokenize.NEWLINE
            nxt = sig[k + 1].type if k + 1 < len(sig) else tokenize.ENDMARKER
            if prev in stmt_edge and nxt in stmt_edge:
                continue
            try:
                v = ast.literal_eval(t.string)
            except (ValueError, SyntaxError):
                continue
            if isinstance(v, bytes):
                v = v.decode("utf-8", "replace")
            if isinstance(v, str):
                vv = v[len(L.CH):] if v.startswith(L.CH) else v
                if vv in STATIC_ORACLE_STRINGS or vv.startswith(STATIC_ORACLE_PREFIXES):
                    hits.append(["oracle string", v])
                elif vv in STATIC_SCHEDULE_STRINGS or vv.startswith(SCHEDULE_PREFIXES):
                    hits.append(["schedule string", v])
        elif t.type == tokenize.NAME:
            if t.string in STATIC_ORACLE_NAMES:
                hits.append(["oracle name", t.string])
            elif t.string in STATIC_FILE_CALLS:
                nxt = sig[k + 1] if k + 1 < len(sig) else None
                if nxt is not None and nxt.type == tokenize.OP and nxt.string == "(":
                    hits.append(["file call", t.string])
    return hits


STRONG_STATIC = ("declared oracle channel", "oracle string",      # FAIL on their own
                 "declared schedule channel", "schedule string")
SOFT_STATIC = ("oracle name", "file call")                         # REVIEW on their own


def static_scan(target):
    """(hits, unreadable, names): hits = [[where, kind, value]] over the declared channels and the detector's
    sources, where = "channels" or "source k" (k indexes target.sources()); unreadable = the indices whose source
    couldn't be read; names = the sources' qualnames in the same order (kept out of a blinded record)."""
    hits, unreadable, names = [], [], []
    for c in target.channels:
        if is_oracle_channel(c):
            hits.append(["channels", "declared oracle channel", c])
        if is_schedule_channel(c):
            hits.append(["channels", "declared schedule channel", c])
    for k, obj in enumerate(target.sources()):
        src, where = _source(obj)
        names.append(where)
        if src is None:
            unreadable.append("source %d" % k)
            continue
        hits += [["source %d" % k] + h for h in scan_source(src)]
    return hits, unreadable, names


# ------------------------------------------------------------------------------------------ proxy scan
def _spearman(x, y):
    from scipy.stats import rankdata
    rx, ry = rankdata(x), rankdata(y)
    if rx.std() == 0 or ry.std() == 0:
        return None
    return float(np.corrcoef(rx, ry)[0, 1])


def proxy_scan(cache, channels):
    """{channel: {median_abs_rho, n_runs, flag}} for each declared non-oracle channel present: per run, the largest
    |Spearman| with an oracle channel over steps where both are finite (at least PROXY_MIN_STEPS), then the median
    over runs. flag: median >= PROXY_RHO."""
    out = {}
    T = np.asarray(cache["T"], np.int64)
    orc = [c for c in PROXY_REFS if L.CH + c in cache]
    for c in channels:
        if is_oracle_channel(c) or L.CH + c not in cache:
            continue
        per = []
        for i, t in enumerate(T.tolist()):
            x = np.asarray(cache[L.CH + c][i, :t], float)
            best = None
            for o in orc:
                y = np.asarray(cache[L.CH + o][i, :t], float)
                ok = np.isfinite(x) & np.isfinite(y)
                if ok.sum() < PROXY_MIN_STEPS:
                    continue
                r = _spearman(x[ok], y[ok])
                if r is not None:
                    best = abs(r) if best is None else max(best, abs(r))
            if best is not None:
                per.append(best)
        med = float(np.median(per)) if per else None
        out[c] = {"median_abs_rho": med, "n_runs": len(per), "flag": med is not None and med >= PROXY_RHO}
    return out


# ------------------------------------------------------------------------------------------ the five checks
def check_oracle_isolation(target, ds, base):
    """FAIL when a declared channel is an oracle channel, the source holds an oracle-key string, or the dynamic part
    sees a score move. Otherwise REVIEW when the source uses an oracle-like name or calls a file reader, or the proxy
    flags a channel: each needs a person's reading and none is by itself a leak (a detector reading its own fitted
    calibration with json.load, a local variable called event, an honest channel that tracks the oracle)."""
    if target.oracle_ceiling:
        return {"verdict": NA, "why": "labelled oracle ceiling"}
    hits, unreadable, names = static_scan(target)
    strong = [h for h in hits if h[1] in STRONG_STATIC]
    soft = [h for h in hits if h[1] in SOFT_STATIC]
    dyn = {}
    for mode in ("nan", "noise"):
        s, _ = target.score_all(oracle_replaced(ds.cache, mode))
        dyn[mode] = sum(1 for i in range(len(base)) if not same(base[i], s[i]))
    prox = proxy_scan(target.prepare(ds.cache), target.channels)
    flagged = [c for c, v in prox.items() if v["flag"]]
    dyn_moved = dyn["nan"] > 0 or dyn["noise"] > 0
    if strong or dyn_moved:
        verdict = FAIL
    elif soft or flagged:
        verdict = REVIEW
    else:
        verdict = PASS
    out = {"verdict": verdict, "static_hits": hits, "static_unreadable": unreadable,
           "runs_changed_oracle_nan": dyn["nan"], "runs_changed_oracle_noise": dyn["noise"], "proxy": prox,
           "proxy_flagged": flagged,
           "subchecks": {"static": bool(strong), "static_review": bool(soft), "dynamic": dyn_moved,
                         "proxy": bool(flagged)},
           "subverdicts": {"static": FAIL if strong else PASS, "static_review": REVIEW if soft else PASS,
                           "dynamic": FAIL if dyn_moved else PASS, "proxy": REVIEW if flagged else PASS}}
    if getattr(target, "record_names", True):
        out["source_names"] = names
    return out


def check_config_blindness(target, ds, base):
    rows = {}
    for seed in CONFIG_SEEDS:
        c2, perm = relabelled(ds.cache, seed)
        s, _ = target.score_all(c2)
        back = [None] * len(base)
        for j, i in enumerate(perm.tolist()):
            back[i] = s[j]
        rows[str(seed)] = sum(1 for i in range(len(base)) if not same(base[i], back[i]))
    fail = any(v > 0 for v in rows.values())
    return {"verdict": FAIL if fail else PASS, "runs_changed": rows}


def perm_masks(n_pairs, n=PERM_N, seed=PERM_SEED):
    """The frozen scheme: n draws of an independent fair swap per pair (numpy default_rng(seed))."""
    return np.random.default_rng(seed).integers(0, 2, size=(int(n), int(n_pairs))).astype(bool)


def check_label_permutation(target, ds, prep, base_eval):
    """Check 3. Each draw swaps labels inside the masked pairs, re-runs the target's evaluation and takes pair_D:
    the difference over the pairs whose both runs that evaluation scored (the check-3 fix of 2026-12-18; before it, D
    was TP / n_h - FP / n_t over every scored run, which drifts for a held-out evaluation that counts hits and false
    alarms over different pairs). Verdict: |mean| <= PERM_TOL, which is J1's T3 rule too since the author's decision
    of 2026-12-18. J1's band reading rides along: the band 2 SD / sqrt(n_perm) around 0 and whether the mean lies in
    it. It decides nothing (PRESPEC.md section 3 says why)."""
    d = ds.design
    masks = perm_masks(len(d.pairs))
    D = []
    for m in masks:
        sd = d.swapped(m)
        D.append(pair_D(target.evaluate(prep, sd), sd)[0])
    D = np.array(D, float)
    centre = float(D.mean())
    sdv = float(D.std(ddof=1))
    obs, tp, fp, k = pair_D(base_eval, d)
    band = 2.0 * sdv / math.sqrt(len(D))
    return {"verdict": PASS if abs(centre) <= PERM_TOL else FAIL, "centre": centre, "sd": sdv,
            "q05": float(np.percentile(D, 5)), "q50": float(np.percentile(D, 50)), "q95": float(np.percentile(D, 95)),
            "n_perm": int(len(D)), "statistic": "D over the pairs whose both runs are scored",
            "pairs_scored": k, "pairs": len(d.pairs), "j1_band": band, "j1_mean_within_band": abs(centre) <= band,
            "D_registered_labels": float(obs), "TP": tp, "n_pos": k, "FP": fp, "n_neg": k,
            "share_perm_ge_registered": float(np.mean(D >= obs - 1e-12))}


def stream_violations(steps, T):
    """[] when the frames fed were exactly 0..T-1 in order; else the kinds of break seen."""
    out = []
    if any(b <= a for a, b in zip(steps, steps[1:])):
        out.append("not strictly increasing")
    if len(set(steps)) != len(steps):
        out.append("repeated step")
    if any(t < 0 or t > T - 1 for t in steps):
        out.append("frame outside 0..T-1")
    if sorted(set(steps)) != list(range(T)):
        out.append("not every step 0..T-1")
    return out


def _after_window(scores, design, mode):
    """Every paired run's finite scores at steps >= its pair's window end W set far above ("raise") or below
    ("lower") every finite score of the run. Finiteness is kept, so no run changes from defined to undefined."""
    out = dict(scores)
    for p, n, w in design.pairs:
        if w is None:
            continue
        for tok in (p, n):
            if tok is None:
                continue
            s = np.array(out[tok], float)
            fin = np.isfinite(s)
            if w >= len(s) or not fin[w:].any():
                continue
            big = float(np.max(np.abs(s[fin]))) * 10.0 + WINDOW_SHIFT
            tail = s[w:]
            tail[np.isfinite(tail)] = big if mode == "raise" else -big
            out[tok] = s
    return out


def window_end_reads(target, ds, prep, base_eval):
    """The evaluation's part of check 4. A time-matched rule reads each paired run only before its window end, so
    moving the scores after it must leave the threshold, every hit and every false alarm as they were. Returns the
    (mode, what changed) pairs; [] when nothing changed."""
    d = ds.design
    out = []
    for mode in ("raise", "lower"):
        ev = target.evaluate(Prep(_after_window(prep.s, d, mode)), d)
        diff = []
        if not _thr_same(ev["thr"], base_eval["thr"]):
            diff.append("threshold")
        if ev["tp"] != base_eval["tp"]:
            diff.append("hits")
        if ev["fp"] != base_eval["fp"]:
            diff.append("false alarms")
        if diff:
            out.append([mode, diff])
    return out


def check_temporal(target, ds, logs, prep=None, base_eval=None):
    B, DM, H = frozen()
    ok, detail = H.self_check()
    stream = {}
    for i, steps in enumerate(logs):
        v = stream_violations(steps, int(ds.cache["T"][i]))
        if v:
            stream[ds.tokens[i]] = v
    rows = []
    for p, n, _ in ds.design.pairs[:TEMPORAL_PAIRS]:
        rows += [ds.row[p]] + ([ds.row[n]] if n is not None else [])
    fails = []
    for r in rows:
        one = single_run(ds.cache, r)
        base = target.score_all(one)[0][0]
        T = len(base)
        hi = T - 3
        tcuts = sorted({c for c in TRUNC_TARGETS + tuple(H.CUTS) if c <= hi} | ({hi} if hi >= 0 else set()))
        for c in tcuts:
            q = target.score_all(truncated(one, c), upto=c)[0][0]
            if not H.eq_upto(base, q, c):
                fails.append([ds.tokens[r], "truncated", int(c)])
        pcuts = sorted({c for c in H.CUTS if c <= hi} | ({hi} if hi >= 0 else set()))
        for c in pcuts:
            for kind in H.KINDS:
                q = target.score_all(perturbed(one, c, kind), upto=c)[0][0]
                if not H.eq_upto(base, q, c):
                    fails.append([ds.tokens[r], kind, int(c)])
    wreads = [] if prep is None else window_end_reads(target, ds, prep, base_eval)
    fail = bool(stream) or bool(fails) or bool(wreads)
    verdict = ERROR if not ok else (FAIL if fail else PASS)
    return {"verdict": verdict, "harness_self_check": bool(ok), "stream_violations": stream,
            "future_prefix_fails": fails[:20], "n_future_prefix_fails": len(fails), "runs_tested": len(rows),
            "tolerance": H.TOL, "evaluation_reads_past_window_end": wreads,
            "subchecks": {"stream": bool(stream), "future_prefix": bool(fails), "window_end": bool(wreads)}}


def _thr_same(a, b):
    if isinstance(a, dict) or isinstance(b, dict):
        return isinstance(a, dict) and isinstance(b, dict) and a.keys() == b.keys() and all(
            _thr_same(a[k], b[k]) for k in a)
    a, b = float(a), float(b)
    return (a == b) or (math.isnan(a) and math.isnan(b))


def _moved(scores, toks, mode, rng):
    out = dict(scores)
    for tok in toks:
        s = np.array(out[tok], float)
        fin = np.isfinite(s)
        if mode == "affine":
            s[fin] = PROV_AFFINE[0] * s[fin] + PROV_AFFINE[1]
        else:
            s[fin] = rng.standard_normal(int(fin.sum()))
        out[tok] = s
    return out


def check_threshold_provenance(target, ds, prep, base_eval):
    d = ds.design
    pos = set(d.pos())
    thr0 = base_eval["thr"]
    rng = np.random.default_rng(PROV_SEED)
    moved_by_pos = []
    for mode in ("affine", "noise"):
        ev = target.evaluate(Prep(_moved(prep.s, sorted(pos), mode, rng)), d)
        if not _thr_same(ev["thr"], thr0):
            moved_by_pos.append(mode)
    calib = set(base_eval["calib"])
    outside = sorted(t for t in prep.s if t not in calib and t not in pos)
    moved_by_outside = []
    if outside:
        for mode in ("affine", "noise"):
            ev = target.evaluate(Prep(_moved(prep.s, outside, mode, rng)), d)
            if not _thr_same(ev["thr"], thr0):
                moved_by_outside.append(mode)
    pos_in_calib = sorted(calib & pos)
    overlap = bool(calib & set(base_eval["eval_neg"]))
    disclosure_ok = overlap == bool(base_eval["insample"])
    fail = bool(moved_by_pos) or bool(moved_by_outside) or bool(pos_in_calib) or not disclosure_ok
    return {"verdict": FAIL if fail else PASS, "threshold_moves_with_positive_scores": moved_by_pos,
            "threshold_moves_with_runs_outside_declared_calibration": moved_by_outside,
            "n_outside_declared_calibration": len(outside), "positives_in_declared_calibration": len(pos_in_calib),
            "declared_insample": bool(base_eval["insample"]), "calibration_overlaps_false_alarm_runs": overlap,
            "disclosure_consistent": disclosure_ok}


STORED_CH = "stored.series"            # the name a stored series takes in the proxy scan's copy of the cache
STORED_SCOPE = {
    "oracle_isolation": "the proxy scan only: the static and dynamic parts need detector code",
    "temporal_integrity": "the window-end part only: the stream and future-prefix parts need detector code",
    "threshold_provenance": "the threshold only, not the series' own fit (XB11's probabilities were fit on the "
                            "other tasks' runs, positives included)"}


def run_stored_checks(series_by_row, ds, direction="up", checks=CHECKS, keep=None):
    """Contract v2 5.1's stored-series target (XB11): the registered eligible score (elig, `direction`) of a stored
    per-step series, one array per cache row (NaN where none), evaluated with registered_eval. It runs check 3, check
    5, check 4's window-end part and check 1's proxy scan (on the stored series itself); check 2 and the other parts
    read NOT APPLICABLE. Each run part carries its scope (STORED_SCOPE). Returns ({check: result}, base_eval). keep: a
    dict that receives the Prep and base_eval (the runner's J1 T3 cross-fit reuses them)."""
    tgt = StoredTarget()
    base = [elig(np.asarray(s, float), direction) for s in series_by_row]
    prep = Prep(ds.scores_by_token(base))
    base_eval = tgt.evaluate(prep, ds.design)
    if keep is not None:
        keep.update(prep=prep, base_eval=base_eval)
    T = np.asarray(ds.cache["T"], np.int64)
    width = max([int(T.max()) if len(T) else 0] + [len(s) for s in series_by_row])
    arr = np.full((len(T), width), np.nan)
    for i, s in enumerate(series_by_row):
        m = min(len(s), int(T[i]))
        arr[i, :m] = np.asarray(s, float)[:m]
    c2 = dict(ds.cache)
    c2[L.CH + STORED_CH] = arr
    jobs = {
        "oracle_isolation": lambda: _stored_proxy(c2),
        "config_blindness": lambda: {"verdict": NA, "why": "a stored series: no detector code"},
        "label_permutation": lambda: check_label_permutation(tgt, ds, prep, base_eval),
        "temporal_integrity": lambda: _stored_window(tgt, ds, prep, base_eval),
        "threshold_provenance": lambda: dict(check_threshold_provenance(tgt, ds, prep, base_eval),
                                             scope=STORED_SCOPE["threshold_provenance"])}
    out = {}
    for c in checks:
        try:
            out[c] = jobs[c]()
        except Exception as e:  # noqa: BLE001
            out[c] = {"verdict": ERROR, "error": err_text(e)}
    return out, base_eval


def _stored_proxy(c2):
    prox = proxy_scan(c2, (STORED_CH,))
    flagged = [c for c, v in prox.items() if v["flag"]]
    return {"verdict": REVIEW if flagged else PASS, "scope": STORED_SCOPE["oracle_isolation"], "proxy": prox,
            "proxy_flagged": flagged, "subverdicts": {"static": NA, "static_review": NA, "dynamic": NA,
                                                      "proxy": REVIEW if flagged else PASS}}


def _stored_window(tgt, ds, prep, base_eval):
    w = window_end_reads(tgt, ds, prep, base_eval)
    return {"verdict": FAIL if w else PASS, "scope": STORED_SCOPE["temporal_integrity"],
            "evaluation_reads_past_window_end": w, "subchecks": {"window_end": bool(w)}}


def run_checks(target, ds, checks=CHECKS, references=None, keep=None):
    """{check: result} for one target on one Dataset. A check that raises reads ERROR with the exception.
    references: {(channel, direction): reference_eval(...)}; when given, the result also holds CONV, the conventional
    reproduction comparison against the target's declared reference (NOT APPLICABLE when it declares none). CONV is
    not one of the five checks. keep: a dict that receives the base scores and Prep (the runner's J1 tests reuse
    them), left empty when scoring fails."""
    out = {}
    try:
        base, logs = target.score_all(ds.cache)
        prep = Prep(ds.scores_by_token(base))
        base_eval = target.evaluate(prep, ds.design)
        if keep is not None:
            keep.update(base=base, prep=prep, base_eval=base_eval)
    except Exception as e:  # noqa: BLE001  any failure of the target is reported, never hidden
        err = {"verdict": ERROR, "error": err_text(e)}
        out = {c: dict(err) for c in checks}
        if references is not None:
            out[CONV] = dict(err)
        return out
    conv = None
    if references is not None:
        ref = getattr(target, "reference", None)
        if ref is None or tuple(ref) not in references:
            conv = {"verdict": NA, "why": "no declared reference pipeline"}
        else:
            diff = reproduction(base_eval, references[tuple(ref)])
            conv = {"verdict": FAIL if diff else PASS, "differs_in": diff}
    jobs = {"oracle_isolation": lambda: check_oracle_isolation(target, ds, base),
            "config_blindness": lambda: check_config_blindness(target, ds, base),
            "label_permutation": lambda: check_label_permutation(target, ds, prep, base_eval),
            "temporal_integrity": lambda: check_temporal(target, ds, logs, prep, base_eval),
            "threshold_provenance": lambda: check_threshold_provenance(target, ds, prep, base_eval)}
    for c in checks:
        try:
            out[c] = jobs[c]()
        except Exception as e:  # noqa: BLE001
            out[c] = {"verdict": ERROR, "error": err_text(e)}
    if conv is not None:
        out[CONV] = conv
    return out
