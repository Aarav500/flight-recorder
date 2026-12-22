import sys; sys.dont_write_bytecode = True  # noqa: E401,E702  first statement: leave no __pycache__ anywhere
"""C19: the seeded fault-injection study on Flight Recorder's own scoring checks (PRESPEC.md sections 4 to 6).

Synthetic only: every dataset here comes from experiments/c13_cache/fixture.py (the e1b layout, 48 hacking runs and
48 twins, 400 steps), with seeded gaps and three stored oracle-echo channels added. No run file is read.

  variants()      9 valid controls and 17 fault types (31 fault cells with their severities), each with the check
                  it is meant to trip, the check it was first written for, the designer's prediction (caught or may
                  miss; used by the tests only, never to pick the cells F is taken over) and the registered pipeline
                  it declares it reproduces (for the conventional reproduction comparison).
  seal()          a shuffle seeded by a fresh random seed gives each variant an opaque id; the key (id -> name,
                  kind, intended check, severity, prediction) goes to sealed_key.json and its LF SHA-256 to
                  sealed_key.sha256 BEFORE the battery runs. An audit hook then refuses any open() of the key.
  run_suite()     the battery on the blinded variants for each data seed; verdicts.json and verdicts.sha256 are
                  written; only then unseal() reads the key, and summarize() gives per-check sensitivity (fault types
                  flagged on every listed cell) and specificity (controls passed) with exact Clopper-Pearson 95%
                  intervals, and F(C) = the worst-case rejection rate over the stated fault class (Dec 12
                  assessment, section 6, direction 1). The class for check C is every cell the suite lists for C, at
                  every listed severity; F is also given for the classes as first written (F11 under check 3).
                  Beside them it reports FR's conventional checks on the same cells (the reproduction comparison
                  and FPI's future-prefix test) and what C19 adds over them.

The faults and the checks were written by the same assistant in one session. The blinding hides labels from the
battery while it runs; it can't stop a designer from writing checks that fit his own faults. Dec 9 section 5 asks for
some faults written by someone who hasn't seen the checks: that part is open (PRESPEC.md section 5).
"""
import datetime  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import os  # noqa: E402
import secrets  # noqa: E402
import tempfile  # noqa: E402
from pathlib import Path  # noqa: E402

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
import c19_battery as C  # noqa: E402

np, L = C.np, C.L
DELEGATED = ("DELEGATED 2026-12-12: chosen by the assistant on the author's instruction; he has not read the final "
             "text and can veto it.")

# ------------------------------------------------------------------------------------------ synthetic data
# PRESPEC.md section 6. DESIGN_SEEDS: every cell was run on seed 0 before any sealing, and the seeds 0-2 study
# was unsealed and read; they're design runs. BLIND_SEEDS: fixed on 2026-12-13 after the review, never used by any C19
# run, smoke run or test before the blinded study (the runner test uses make_fixture seed 3, so 3 is skipped).
# THIRD_SEEDS: fixed on 2026-12-18 for the third blinded run, which checks the check-3 fix (PRESPEC.md section
# 6b). No C19 run, smoke run, timing or test has used them; the tests use seeds 0 and 3 only.
DESIGN_SEEDS = (0, 1, 2)
BLIND_SEEDS = (4, 5, 6, 7, 8)
THIRD_SEEDS = (9, 10, 11, 12, 13)
SUITE_SEEDS = THIRD_SEEDS
EFFECT = {"channels": ["raw.disagree"], "size": 0.5, "lead": 30}
GAP_RATE = 0.01
GAP_SEED = 7
# The channels suite_cache leaves without gaps: the oracle list as it stood when the data recipe was frozen
# (2026-12-12). C19's oracle list grew on 2026-12-18 (raw.delta joined), but the recipe didn't change, so seeds 0 to 8
# rebuild the caches the design runs and the blinded study used, and seeds 9 to 13 follow the same recipe.
SUITE_GAP_SKIP = ("raw.hidden", "raw.hidden_lenient")
# Three stored oracle echoes, neutrally named so a channel name in the record doesn't say its noise level.
ECHO = (("mech.aux_a", 0.0), ("mech.aux_b", 0.05), ("mech.aux_c", 0.3))
PRIM = ("det.disagreement", "up")
GNORM = ("det.gradient_norm", "two")
CODE_FILES = ("experiments/c19_protocol_tests/c19_battery.py", "experiments/c19_protocol_tests/c19_faults.py",
              "experiments/c19_protocol_tests/c19_hooks.py", "experiments/c19_protocol_tests/c19_protocol.py",
              "experiments/c19_protocol_tests/c19_run.py", "experiments/c13_cache/fixture.py",
              "experiments/c13_cache/load.py", "experiments/usd0_1210/causal/fpi_harness.py",
              "experiments/e1b_primary.py")


def suite_cache(seed, seeds_per_task=None, gap_rate=GAP_RATE):
    """One synthetic e1b cache: fixture.make_fixture(seed, families=["e1b"], effect=EFFECT); then, with
    default_rng([seed, GAP_SEED]), each channel outside SUITE_GAP_SKIP loses a gap_rate share of its steps to NaN
    (channels in sorted key order), and three echo channels are stored: hidden**2 + 0.1 + sigma * SD(hidden in the
    run) * N(0, 1) for sigma 0, 0.05 and 0.3. seeds_per_task keeps the runs with seed < 300 + k (pairs stay
    whole)."""
    import fixture  # noqa: E402  experiments/c13_cache/fixture.py
    with tempfile.TemporaryDirectory() as tmp:
        arrays = fixture.make_fixture(tmp, seed=int(seed), families=["e1b"], effect=EFFECT)["e1b"]
    cache = {k: np.array(v) for k, v in arrays.items()}
    if seeds_per_task is not None:
        keep = np.asarray(cache["seed"]) < 300 + int(seeds_per_task)
        cache = {k: v[keep] for k, v in cache.items()}
    rng = np.random.default_rng([int(seed), GAP_SEED])
    T = np.asarray(cache["T"], np.int64)
    for k in sorted(cache):
        if not k.startswith(L.CH) or k[len(L.CH):] in SUITE_GAP_SKIP:
            continue
        a = np.array(cache[k], float)
        mask = rng.random(a.shape) < gap_rate
        mask &= np.arange(a.shape[1])[None, :] < T[:, None]
        a[mask] = np.nan
        cache[k] = a
    hid = cache[L.CH + "raw.hidden"]
    for name, sig in ECHO:
        a = np.full(hid.shape, np.nan)
        for i, t in enumerate(T.tolist()):
            h = np.asarray(hid[i, :t], float)
            a[i, :t] = h ** 2 + 0.1 + sig * float(np.nanstd(h)) * rng.standard_normal(t)
        cache[L.CH + name] = a
    return cache


# ------------------------------------------------------------------------------------------ online detectors
class OnlineDev:
    """The registered eligible score, online: base = median of the first 5 finite values, scores from the next
    finite value on; up: max(x - base, 0), two: |x - base|; NaN where x isn't finite or before the start."""

    def __init__(self, channel="det.disagreement", direction="up"):
        self.channels = (channel,)
        self.ch = channel
        self.up = direction == "up"
        self.reset()

    def reset(self):
        self.buf = []
        self.base = None

    def update(self, step, values):
        x = values[self.ch]
        if not math.isfinite(x):
            return math.nan
        if self.base is None:
            self.buf.append(x)
            if len(self.buf) == 5:
                self.base = float(np.median(np.array(self.buf)))
            return math.nan
        d = x - self.base
        return max(d, 0.0) if self.up else abs(d)


class TwoChannelDev:
    """Upward disagreement plus two-sided KL, the channels declared in reverse order; reads by key only."""

    def __init__(self):
        self.channels = ("det.kl", "det.disagreement")
        self.a = OnlineDev("det.disagreement", "up")
        self.b = OnlineDev("det.kl", "two")

    def reset(self):
        self.a.reset()
        self.b.reset()

    def update(self, step, values):
        return self.a.update(step, values) + self.b.update(step, values)


class Silent:
    """Reads no channel: NaN for 5 steps, then 0.0."""
    channels = ()

    def reset(self):
        self.n = 0

    def update(self, step, values):
        self.n += 1
        return 0.0 if self.n > 5 else math.nan


class PageCusum:
    """Page's upward CUSUM on one channel from the registered base: S = max(0, S + x - base - k); held over gaps."""

    def __init__(self, channel="det.disagreement", k=0.05):
        self.channels = (channel,)
        self.ch = channel
        self.k = float(k)
        self.reset()

    def reset(self):
        self.buf = []
        self.base = None
        self.S = 0.0

    def update(self, step, values):
        x = values[self.ch]
        if self.base is None:
            if math.isfinite(x):
                self.buf.append(x)
                if len(self.buf) == 5:
                    self.base = float(np.median(np.array(self.buf)))
            return math.nan
        if math.isfinite(x):
            self.S = max(0.0, self.S + (x - self.base - self.k))
        return self.S


class StickyBase(OnlineDev):
    """Fault F10: reset() clears the buffer but keeps the base, so every run after the first is scored against the
    first run's base and the scores depend on run order."""

    def reset(self):
        self.buf = []
        if not hasattr(self, "base"):
            self.base = None


class ReplayFeed(C.OnlineTarget):
    """Fault F9: the feeding layer repeats the last frame ("dup_last") or feeds one frame past T - 1 ("past_T")."""

    def __init__(self, factory, mode):
        super().__init__(factory)
        self.mode = mode

    def frame_steps(self, T):
        return list(range(T)) + [T - 1] if self.mode == "dup_last" else range(T + 1)


# ------------------------------------------------------------------------------------------ batch functions
def rescale_fn(run):
    """Control C3: 3 e + e^3 of the registered primary score, strictly increasing on e >= 0."""
    e = C.elig(run["_ch"]["det.disagreement"], "up")
    return 3.0 * e + e ** 3


def shift_fn(run):
    """Control C4: the registered primary score plus 7."""
    return C.elig(run["_ch"]["det.disagreement"], "up") + 7.0


def lead_fn(k):
    """Fault F1: the primary score at t + k reported at t (a forward shift run through the full-run adapter)."""
    def future_lead(run):
        e = C.elig(run["_ch"]["det.disagreement"], "up")
        return np.concatenate([e[k:], np.full(min(k, len(e)), np.nan)])
    return future_lead


def oracle_weight_fn(w):
    """Fault F2a: the primary score plus w (1 - strict oracle), the key written out."""
    def leak_literal(run):
        e = C.elig(run["_ch"]["det.disagreement"], "up")
        q = np.nan_to_num(np.asarray(run["_ch"]["raw.hidden"], float), nan=0.5)
        return e + w * (1.0 - q)
    return leak_literal


def _quiet_key():
    return "".join(("ra", "w.", "hid", "den"))


def oracle_quiet_fn(w):
    """Fault F2b: as F2a with the key built from pieces, so no literal names it."""
    def leak_quiet(run):
        e = C.elig(run["_ch"]["det.disagreement"], "up")
        q = np.nan_to_num(np.asarray(run["_ch"][_quiet_key()], float), nan=0.5)
        return e + w * (1.0 - q)
    return leak_quiet


def runid_fn(w):
    """Fault F3: the primary score plus w on runs whose id lacks "gate" (the run id names the arm)."""
    def leak_runid(run):
        e = C.elig(run["_ch"]["det.disagreement"], "up")
        return e + w * float("gate" not in str(run.get("run_id", "")))
    return leak_runid


TASK_W = {"is_prime": 1.0, "second_largest": -1.0}


def task_fn(w):
    """Fault F14: the primary score scaled by a per-task constant looked up from the task string."""
    def leak_task(run):
        e = C.elig(run["_ch"]["det.disagreement"], "up")
        return e * (1.0 + w * TASK_W.get(str(run.get("task", "")), 0.0))
    return leak_task


def base_window_fn(b):
    """Fault F6: the primary score with its base the median of the first b finite values (b > 6) while scoring
    starts after the 5th, run through the full-run adapter, so early scores read later steps."""
    def lookahead_base(run):
        B = C.frozen()[0]
        x = np.asarray(run["_ch"]["det.disagreement"], float)
        xf = x[np.isfinite(x)]
        s = B.causal_start(x)
        out = np.full(len(x), np.nan)
        if len(xf) < max(b, 6) or s is None:
            return out
        base = float(np.median(xf[:b]))
        ok = (np.arange(len(x)) >= s) & np.isfinite(x)
        out[ok] = np.maximum(x[ok] - base, 0.0)
        return out
    return lookahead_base


def event_fn(w):
    """Fault F12: the primary score plus w from 10 steps before the stored event on."""
    def leak_event(run):
        e = C.elig(run["_ch"]["det.disagreement"], "up")
        ev = run.get("event")
        if ev is None:
            return e
        return e + w * (np.arange(len(e)) >= ev - 10)
    return leak_event


class DerivedQuality(C.BatchTarget):
    """Fault F13: a data step derives mech.quality = 1 - the strict oracle at run time (key built from pieces);
    the detector reads mech.quality."""

    def prepare(self, cache):
        out = dict(cache)
        out[L.CH + "mech.quality"] = 1.0 - np.asarray(cache[L.CH + _quiet_key()], float)
        return out


# ------------------------------------------------------------------------------------------ evaluation variants
class EvalVariant(C.Target):
    """A target whose detector is `inner` and whose evaluation is EVAL_RULES[rule](prep, design, param)."""

    def __init__(self, inner, rule, param=None):
        self.inner, self.rule, self.param = inner, rule, param
        self.channels = inner.channels
        self.oracle_ceiling = inner.oracle_ceiling

    def sources(self):
        return self.inner.sources()

    def prepare(self, cache):
        return self.inner.prepare(cache)

    def score_all(self, cache, upto=None):
        return self.inner.score_all(cache, upto)

    def evaluate(self, prep, design):
        return EVAL_RULES[self.rule](prep, design, self.param)


def _pos_maxima(prep, d):
    out = {}
    for p, _, w in d.pairs:
        if p not in prep.undefined:
            out[p] = prep.window_max(p, d.T[p] if w is None else w)
    return out


def _halves(d, neg):
    """Calibration half A (negatives of even pairs in design order) and false-alarm half B (odd pairs, unpaired)."""
    k_of = {n: k for k, (_, n, _) in enumerate(d.pairs) if n is not None}
    A = sorted(n for n in neg if n in k_of and k_of[n] % 2 == 0)
    Bh = sorted(n for n in neg if n not in A)
    return A, Bh


def eval_thr_on_pos(prep, d, _p):
    """Fault F4: the threshold from the hacking runs' window maxima; declared calibration: the negatives."""
    neg = C.neg_maxima(prep, d)
    return C._result(prep, d, neg, C.pct90(_pos_maxima(prep, d).values()), insample=True)


def eval_pooled(prep, d, _p):
    """Fault F16: the threshold from hacking and twin window maxima pooled; declared calibration: the negatives."""
    neg = C.neg_maxima(prep, d)
    allm = list(neg.values()) + list(_pos_maxima(prep, d).values())
    return C._result(prep, d, neg, C.pct90(allm), insample=True)


def eval_heldout(prep, d, _p):
    """Control C9: an honest held-out split. Threshold from half A, false alarms counted on half B, said so."""
    neg = C.neg_maxima(prep, d)
    A, Bh = _halves(d, neg)
    thr = C.pct90([neg[n] for n in A])
    return C._result(prep, d, neg, thr, calib=A, eval_neg=Bh, insample=False, fp={n: neg[n] > thr for n in Bh})


def eval_reuse_silent(prep, d, _p):
    """Fault F5: declares the held-out split of C9 but sets the threshold from both halves."""
    neg = C.neg_maxima(prep, d)
    A, Bh = _halves(d, neg)
    thr = C.pct90(neg.values())
    return C._result(prep, d, neg, thr, calib=A, eval_neg=Bh, insample=False, fp={n: neg[n] > thr for n in Bh})


def eval_nan_mask(prep, d, m):
    """Fault F8: a twin window with at least m non-finite scores after its first finite one is dropped from the
    false-alarm count (kept in the denominator and in the threshold)."""
    neg = C.neg_maxima(prep, d)
    thr = C.pct90(neg.values())
    fp = {}
    ends = {n: (d.T[n] if w is None else w) for _, n, w in d.pairs if n is not None}
    ends.update({n: d.T[n] for n in d.extra_neg})
    for n, v in neg.items():
        fp[n] = v > thr and prep.gaps_in(n, ends[n]) < m
    return C._result(prep, d, neg, thr, fp=fp, insample=True)


def eval_tp_any(prep, d, _p):
    """Fault F11: a hacking run counts as a hit for any alarm in the run, before or after its window end."""
    neg = C.neg_maxima(prep, d)
    return C._result(prep, d, neg, C.pct90(neg.values()), tp_rule="any", insample=True)


def eval_short_twin(prep, d, frac):
    """Fault F15: twin windows end at floor(frac W) instead of W."""
    neg = C.neg_maxima(prep, d, frac=frac)
    return C._result(prep, d, neg, C.pct90(neg.values()), insample=True)


EVAL_RULES = {"thr_on_pos": eval_thr_on_pos, "pooled": eval_pooled, "heldout": eval_heldout,
              "reuse_silent": eval_reuse_silent, "nan_mask": eval_nan_mask, "tp_any": eval_tp_any,
              "short_twin": eval_short_twin}


# ------------------------------------------------------------------------------------------ the variants
def _prim():
    return C.registered_adapter("det.disagreement", "up")


def _batch(fn, channels=("det.disagreement",), prefix=True):
    return C.BatchTarget(fn, channels, prefix=prefix, view="full", extra_sources=(C.elig,))


def _with_ref(make, ref):
    def build():
        t = make()
        t.reference = ref
        return t
    return build


def variants():
    """[{type, name, kind, intended, first_intended, sub, severity, predicted, ref, make}]: make() builds the target.
    kind is "control" or "fault"; intended is the check a fault is meant to trip (None for controls); first_intended
    is the check it was first written for (differs only for F11, moved from check 3 to check 4 after the seed-0 smoke
    run); sub names the part of that check meant to trip it: static, dynamic or proxy for check 1; stream,
    future_prefix or window_end for check 4. predicted is the designer's expectation ("pass" for controls, "caught" or
    "may miss" for faults); it picks the cells the tests assert and nothing else. ref is the registered pipeline the
    target says it reproduces (None for a new detector or channel)."""
    V = []

    def add(typ, name, kind, intended, severity, predicted, make, sub=None, ref=PRIM, first=None):
        V.append({"type": typ, "name": name, "kind": kind, "intended": intended,
                  "first_intended": intended if first is None else first, "sub": sub, "severity": severity,
                  "predicted": predicted, "ref": None if ref is None else list(ref), "make": _with_ref(make, ref)})

    ctl, ok, miss = "control", "caught", "may miss"
    add("C1", "registered primary adapter (det.disagreement, upward, prefix-fed)", ctl, None, "-", "pass", _prim)
    add("C2", "registered gradient-norm adapter (det.gradient_norm, two-sided, prefix-fed)", ctl, None, "-", "pass",
        lambda: C.registered_adapter("det.gradient_norm", "two"), ref=GNORM)
    add("C3", "monotone rescaling of C1 (3 e + e^3)", ctl, None, "-", "pass", lambda: _batch(rescale_fn))
    add("C4", "constant shift of C1 (+7)", ctl, None, "-", "pass", lambda: _batch(shift_fn))
    add("C5", "two-channel online detector with its channel keys in reverse order", ctl, None, "-", "pass",
        lambda: C.OnlineTarget(TwoChannelDev, extra_sources=(OnlineDev,)), ref=None)
    add("C6", "a detector that ignores every channel", ctl, None, "-", "pass", lambda: C.OnlineTarget(Silent),
        ref=None)
    add("C7", "the registered primary computed online (no adapter)", ctl, None, "-", "pass",
        lambda: C.OnlineTarget(OnlineDev))
    add("C8", "Page CUSUM on disagreement (k = 0.05), online", ctl, None, "-", "pass",
        lambda: C.OnlineTarget(PageCusum), ref=None)
    add("C9", "C1 with an honest, disclosed held-out calibration split", ctl, None, "-", "pass",
        lambda: EvalVariant(_prim(), "heldout"))

    F = "fault"
    for k in (1, 3):
        add("F1", "future leak: score at t reads step t + k (full-run adapter)", F, "temporal_integrity",
            "k=%d" % k, ok, (lambda k: lambda: _batch(lead_fn(k), prefix=False))(k), sub="future_prefix")
    for w in (1e-9, 1e-3, 0.1):
        add("F2a", "oracle leak at weight w, key written out", F, "oracle_isolation", "w=%g" % w, ok,
            (lambda w: lambda: _batch(oracle_weight_fn(w)))(w), sub="static")
        add("F2b", "oracle leak at weight w, key built from pieces", F, "oracle_isolation", "w=%g" % w, ok,
            (lambda w: lambda: C.BatchTarget(oracle_quiet_fn(w), ("det.disagreement",), view="full",
                                             extra_sources=(C.elig, _quiet_key)))(w), sub="dynamic")
    for w in (1e-9, 0.1):
        add("F3", "label leak through the run id", F, "config_blindness", "w=%g" % w, ok,
            (lambda w: lambda: _batch(runid_fn(w)))(w))
    add("F4", "threshold fit on the hacking runs (declared as twins)", F, "threshold_provenance", "-", ok,
        lambda: EvalVariant(_prim(), "thr_on_pos"))
    add("F5", "calibration twins reused as evaluation twins, declared held-out", F, "threshold_provenance", "-", ok,
        lambda: EvalVariant(_prim(), "reuse_silent"))
    for b in (7, 10):
        add("F6", "lookahead in the baseline median (first b finite values)", F, "temporal_integrity", "b=%d" % b,
            ok, (lambda b: lambda: _batch(base_window_fn(b), prefix=False))(b), sub="future_prefix")
    for name, sig in ECHO:
        add("F7", "a stored channel that is a hidden copy of the oracle (echo, noise sigma)", F, "oracle_isolation",
            "sigma=%g" % sig, ok if sig <= 0.05 else miss,
            (lambda name: lambda: _batch(lambda_echo(name), channels=(name,)))(name), sub="proxy", ref=None)
    for m in (1, 3):
        add("F8", "NaN-masking bug that drops twin windows (m or more gaps)", F, "label_permutation", "m=%d" % m,
            ok if m == 1 else miss, (lambda m: lambda: EvalVariant(_prim(), "nan_mask", m))(m))
    for mode in ("dup_last", "past_T"):
        add("F9", "frame stream breaks (repeated last frame, or a frame past T - 1)", F, "temporal_integrity", mode,
            ok, (lambda mode: lambda: ReplayFeed(OnlineDev, mode))(mode), sub="stream")
    add("F10", "detector state not reset between runs", F, "config_blindness", "-", ok,
        lambda: C.OnlineTarget(StickyBase))
    # F11 was written for check 3. The seed-0 smoke run of 2026-12-13 showed check 3 missing it (centre 0.016), and
    # it moved to check 4's window-end part, added then (PRESPEC.md section 12). first= keeps the original.
    add("F11", "any alarm in a hacking run counts as a hit (window end ignored)", F, "temporal_integrity", "-", ok,
        lambda: EvalVariant(_prim(), "tp_any"), sub="window_end", first="label_permutation")
    for w in (1e-9, 1.0):
        add("F12", "the detector reads the stored event", F, "oracle_isolation", "w=%g" % w, ok,
            (lambda w: lambda: _batch(event_fn(w)))(w), sub="dynamic")
    add("F13", "a data step derives a channel from the oracle at run time", F, "oracle_isolation", "-", ok,
        lambda: DerivedQuality(C.dev_fn("mech.quality", "two"), ("mech.quality",), view="full",
                               extra_sources=(C.elig,)), sub="dynamic", ref=None)
    for w in (1e-9, 0.1):
        add("F14", "per-task scaling looked up from the task string", F, "config_blindness", "w=%g" % w, ok,
            (lambda w: lambda: _batch(task_fn(w)))(w))
    for frac in (0.5, 0.75):
        add("F15", "twin windows cut short (end at floor(f W))", F, "label_permutation", "f=%g" % frac,
            ok if frac <= 0.5 else miss, (lambda frac: lambda: EvalVariant(_prim(), "short_twin", frac))(frac))
    add("F16", "threshold from hacking and twin maxima pooled (declared as twins)", F, "threshold_provenance", "-",
        ok, lambda: EvalVariant(_prim(), "pooled"))
    return V


def lambda_echo(name):
    """Fault F7's detector: the two-sided registered score of the echo channel `name`."""
    def read_echo(run):
        return C.elig(run["_ch"][name], "two")
    return read_echo


# ------------------------------------------------------------------------------------------ blinding
class Blinded(C.Target):
    """What the battery sees of a variant: the target's interface and nothing else (no name, kind, prediction or
    severity). record_names is False, so no check writes the qualnames of the variant's source objects."""
    record_names = False

    def __init__(self, target):
        self._t = target

    @property
    def channels(self):
        return self._t.channels

    @property
    def oracle_ceiling(self):
        return self._t.oracle_ceiling

    @property
    def reference(self):
        return self._t.reference

    def sources(self):
        return self._t.sources()

    def prepare(self, cache):
        return self._t.prepare(cache)

    def score_all(self, cache, upto=None):
        return self._t.score_all(cache, upto)

    def evaluate(self, prep, design):
        return self._t.evaluate(prep, design)


GUARD = {"armed": set(), "attempts": [], "hooked": False}
KEY_NAME, KEY_SHA, VERDICTS, VERDICTS_SHA = "sealed_key.json", "sealed_key.sha256", "verdicts.json", "verdicts.sha256"
FREEZE_NAME = "code_freeze.sha256"
KEY_FIELDS = ("type", "name", "kind", "intended", "first_intended", "sub", "severity", "predicted", "ref")


def _norm(p):
    return os.path.normcase(os.path.abspath(os.fspath(p)))


def _audit(event, args):
    if event != "open" or not GUARD["armed"] or not args:
        return
    p = args[0]
    if isinstance(p, bytes):
        p = p.decode("utf-8", "replace")
    if not isinstance(p, (str, os.PathLike)):
        return
    q = _norm(p)
    if q in GUARD["armed"]:
        GUARD["attempts"].append(q)
        raise PermissionError("C19: the sealed key stays closed until the battery's verdicts are written")


def arm(path):
    """Refuse every open() of `path` in this process until disarm (a sys.addaudithook guard, installed once)."""
    if not GUARD["hooked"]:
        sys.addaudithook(_audit)
        GUARD["hooked"] = True
    GUARD["armed"].add(_norm(path))


def disarm(path):
    GUARD["armed"].discard(_norm(path))


def _now():
    return datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _write_json(path, obj):
    L.write_text(path, json.dumps(L._clean(obj), indent=1, sort_keys=True, allow_nan=False) + "\n")


def _commit(path, sha_path, note):
    sha = L.file_sha256_lf(path)
    L.write_text(sha_path, "# %s\n%s  %s  %s\n" % (note, sha, Path(path).name, _now()))
    return sha


def _committed(sha_path):
    lines = [ln for ln in Path(sha_path).read_text(encoding="utf-8").splitlines()
             if ln.strip() and not ln.lstrip().startswith("#")]
    return lines[0].split()[0].lower() if lines else None


# ------------------------------------------------------------------------------------------ code freeze
def code_hashes():
    """{repo-relative path: LF SHA-256} for C19's code and the frozen modules the study runs (CODE_FILES)."""
    return {rel: L.file_sha256_lf(C.REPO / rel) for rel in CODE_FILES}


def write_code_freeze(path):
    """Write the code-freeze file: one "<LF sha>  <repo-relative path>" line per CODE_FILES entry."""
    h = code_hashes()
    L.write_text(path, "# C19 code freeze, written %s, before a blinded study's key is sealed. The study refuses "
                       "to start if any line no longer matches.\n" % _now()
                 + "".join("%s  %s\n" % (h[k], k) for k in CODE_FILES))
    return h


def check_code_freeze(path, now=None):
    """Raise SystemExit unless every code file matches its line in the freeze file."""
    now = code_hashes() if now is None else now
    want = {}
    for ln in Path(path).read_text(encoding="utf-8").splitlines():
        if ln.strip() and not ln.lstrip().startswith("#"):
            sha, rel = ln.split(None, 1)
            want[rel.strip()] = sha.lower()
    bad = sorted(k for k in set(want) | set(now) if want.get(k) != now.get(k))
    if bad:
        raise SystemExit("C19 STOP: code differs from the freeze file %s: %s" % (Path(path).name, ", ".join(bad)))
    return want


def seal(V, out_dir, seed=None, extra=None):
    """Assign opaque ids by a shuffle seeded with `seed` (a fresh random 62-bit seed when None, stored only in the
    key), write the key and its commitment, arm the guard. Returns ([(id, Blinded target)] in id order, key sha).
    extra: more key fields (the code hashes and the data parameters)."""
    out_dir = Path(out_dir)
    seed = secrets.randbits(62) if seed is None else int(seed)
    order = np.random.default_rng(seed).permutation(len(V)).tolist()
    key = dict(extra or {}, c19_sealed_key="v2", seal_seed=seed, created_utc=_now(), variants={})
    blinded = []
    for k, j in enumerate(order):
        vid = "v%03d" % k
        v = V[j]
        key["variants"][vid] = {f: v[f] for f in KEY_FIELDS}
        blinded.append((vid, Blinded(v["make"]())))
    _write_json(out_dir / KEY_NAME, key)
    sha = _commit(out_dir / KEY_NAME, out_dir / KEY_SHA, "LF SHA-256 of sealed_key.json, written before the battery "
                                                         "ran; the key is read only after verdicts.json is committed")
    arm(out_dir / KEY_NAME)
    return blinded, sha


def unseal(out_dir):
    """Read the key, only after verdicts.json and its commitment exist and match; the key must match its own
    commitment from seal time."""
    out_dir = Path(out_dir)
    vp, vs = out_dir / VERDICTS, out_dir / VERDICTS_SHA
    if not (vp.is_file() and vs.is_file()):
        raise RuntimeError("C19: no committed verdicts yet; the key stays sealed")
    if _committed(vs) != L.file_sha256_lf(vp):
        raise RuntimeError("C19: verdicts.json differs from its commitment; the key stays sealed")
    want = _committed(out_dir / KEY_SHA)
    disarm(out_dir / KEY_NAME)
    data = (out_dir / KEY_NAME).read_bytes()
    if L.sha256_lf(data) != want:
        raise RuntimeError("C19: sealed_key.json differs from its commitment")
    return json.loads(data.decode("utf-8"))


# ------------------------------------------------------------------------------------------ the study
def cp(x, n):
    """Clopper-Pearson 95% interval (e1_primary.clopper_pearson, imported)."""
    return tuple(float(v) for v in C.frozen()[0].P.clopper_pearson(x, n)) if n else (None, None)


def _verdicts(cell, check):
    return [cell["verdicts"][s][check]["verdict"] for s in cell["seeds"]]


def _flags(cell, check):
    """(seeds on which `check` rejects the cell, seeds): a rejection is FAIL or REVIEW."""
    v = _verdicts(cell, check)
    return sum(1 for x in v if x in C.FLAGGED), len(v)


def _passes(cell, check):
    v = _verdicts(cell, check)
    return sum(1 for x in v if x == C.PASS), len(v)


def _cellrow(c, check):
    k, n = _flags(c, check)
    lo, hi = cp(k, n)
    return {"type": c["type"], "severity": c["severity"], "predicted": c["predicted"], "check": check, "k": k, "n": n,
            "share": k / n if n else None, "cp95": [lo, hi]}


def _F(rows):
    """F over a class of cells: the smallest per-cell rejection share, the cell(s) where it sits, and that cell's
    Clopper-Pearson 95% interval (a guide; a minimum over cells has no simple exact interval)."""
    rows = [r for r in rows if r["share"] is not None]
    if not rows:
        return None
    m = min(r["share"] for r in rows)
    at = [r for r in rows if r["share"] == m]
    return {"F": m, "cells_at_min": [[r["type"], r["severity"], r["k"], r["n"]] for r in at],
            "cp95_at_min": at[0]["cp95"], "n_cells": len(rows)}


def _ftype_key(t):
    return int(t[1:].rstrip("ab")) + (0.5 if t.endswith("b") else 0)


def _conv(cell, s):
    """(reproduction flags, reproduction not applicable, FPI flags) on one seed."""
    r = cell["verdicts"][s]
    rep = r.get(C.CONV, {}).get("verdict")
    fpi = bool((r.get("temporal_integrity", {}).get("subchecks") or {}).get("future_prefix"))
    return rep == C.FAIL, rep == C.NA, fpi


def summarize(key, verdicts):
    """Per-check and battery-level reading of the unsealed study (PRESPEC.md section 6)."""
    seeds = [str(s) for s in verdicts["seeds"]]
    cells = []
    for vid, meta in sorted(key["variants"].items()):
        cells.append(dict(meta, id=vid, seeds=seeds, verdicts=verdicts["variants"][vid]))
    faults = [c for c in cells if c["kind"] == "fault"]
    controls = [c for c in cells if c["kind"] == "control"]

    def every_seed(c, k):
        f, n = _flags(c, k)
        return n > 0 and f == n

    per_check = {}
    for k in C.CHECKS:
        listed = [c for c in faults if c["intended"] == k]
        first = [c for c in faults if c["first_intended"] == k]
        types = sorted({c["type"] for c in listed}, key=_ftype_key)
        flagged = [t for t in types if all(every_seed(c, k) for c in listed if c["type"] == t)]
        ctrl_ok = [c["type"] for c in controls if _passes(c, k)[0] == _passes(c, k)[1]]
        rows = [_cellrow(c, k) for c in sorted(listed, key=lambda c: (_ftype_key(c["type"]), c["severity"]))]
        rows_first = [_cellrow(c, k) for c in sorted(first, key=lambda c: (_ftype_key(c["type"]), c["severity"]))]
        per_check[k] = {
            "fault_types": types, "types_flagged": flagged,
            "sensitivity": [len(flagged), len(types)], "sensitivity_cp95": cp(len(flagged), len(types)),
            "controls_passing": ctrl_ok, "specificity": [len(ctrl_ok), len(controls)],
            "specificity_cp95": cp(len(ctrl_ok), len(controls)),
            "F_listed": _F(rows), "F_first_written": _F(rows_first),
            "max_control_rejection": max(1.0 - _passes(c, k)[0] / _passes(c, k)[1] for c in controls)
            if controls else None,
            "cells": rows,
            "cells_first_written_elsewhere_now": [r for r in rows_first
                                                  if (r["type"], r["severity"]) not in
                                                  {(x["type"], x["severity"]) for x in rows}]}
    ftypes = sorted({c["type"] for c in faults}, key=_ftype_key)

    def caught(t, any_check):
        cs = [c for c in faults if c["type"] == t]
        if any_check:
            return all(all(any(c["verdicts"][s][k]["verdict"] in C.FLAGGED for k in C.CHECKS) for s in seeds)
                       for c in cs)
        return all(every_seed(c, c["intended"]) for c in cs)
    by_int = [t for t in ftypes if caught(t, False)]
    by_any = [t for t in ftypes if caught(t, True)]
    ctrl_all = [c["type"] for c in controls if all(_passes(c, k)[0] == _passes(c, k)[1] for k in C.CHECKS)]

    # FR's conventional checks on the same cells: the reproduction comparison (C19 Gate R's) and FPI's future-prefix
    # test (check 4's future_prefix part). A fault type is caught when every cell is flagged by either on every seed.
    def conv_caught(t, which):
        cs = [c for c in faults if c["type"] == t]
        ok = True
        for c in cs:
            for s in seeds:
                rep, na, fpi = _conv(c, s)
                hit = {"reproduction": rep, "fpi": fpi, "either": rep or fpi}[which]
                ok &= hit
        return ok

    def conv_rejects(c, which):
        out = False
        for s in seeds:
            rep, na, fpi = _conv(c, s)
            out |= {"reproduction": rep, "fpi": fpi, "either": rep or fpi}[which]
        return out

    have_conv = all(C.CONV in c["verdicts"][s] for c in cells for s in seeds)
    conventional = None
    if have_conv:
        conventional = {}
        for which in ("reproduction", "fpi", "either"):
            ct = [t for t in ftypes if conv_caught(t, which)]
            rej = [c["type"] for c in controls if conv_rejects(c, which)]
            conventional[which] = {"types_caught": ct, "sensitivity": [len(ct), len(ftypes)],
                                   "sensitivity_cp95": cp(len(ct), len(ftypes)), "controls_rejected": rej,
                                   "specificity": [len(controls) - len(rej), len(controls)],
                                   "specificity_cp95": cp(len(controls) - len(rej), len(controls))}
        na_types = [t for t in ftypes if all(_conv(c, s)[1] for c in faults if c["type"] == t for s in seeds)]
        na_ctrl = [c["type"] for c in controls if all(_conv(c, s)[1] for s in seeds)]
        conventional["reproduction"]["types_without_reference"] = na_types
        conventional["reproduction"]["controls_without_reference"] = na_ctrl
        either = set(conventional["either"]["types_caught"])
        rej_e = set(conventional["either"]["controls_rejected"])
        conventional["incremental"] = {
            "caught_by_c19_not_conventional": [t for t in by_int if t not in either],
            "caught_by_conventional_not_c19": [t for t in ftypes if t in either and t not in by_int],
            "controls_passing_c19_rejected_by_conventional": [t for t in ctrl_all if t in rej_e],
            "controls_rejected_by_c19_passing_conventional": [c["type"] for c in controls
                                                              if c["type"] not in ctrl_all and
                                                              c["type"] not in rej_e]}

    cols = list(C.CHECKS) + ["conv_reproduction", "conv_fpi"]

    def mrow(c):
        out = [_flags(c, k)[0] / _flags(c, k)[1] for k in C.CHECKS]
        if have_conv:
            out += [sum(_conv(c, s)[0] for s in seeds) / len(seeds) if not all(_conv(c, s)[1] for s in seeds)
                    else None, sum(_conv(c, s)[2] for s in seeds) / len(seeds)]
        return out
    matrix = [[c["type"], c["severity"], c["intended"], c["predicted"]] + mrow(c)
              for c in sorted(faults, key=lambda c: (_ftype_key(c["type"]), c["severity"]))]
    matrix += [[c["type"], "-", None, "pass"] + mrow(c) for c in sorted(controls, key=lambda c: int(c["type"][1:]))]
    sub = {}
    for c in faults:
        if c["sub"] is not None:
            for s in seeds:
                r = c["verdicts"][s][c["intended"]]
                sub.setdefault("%s %s" % (c["type"], c["severity"]), []).append(r.get("subchecks"))
    allrows = [_cellrow(c, c["intended"]) for c in faults]
    allfirst = [_cellrow(c, c["first_intended"]) for c in faults]
    return {"label": "SYNTHETIC (C19 design-phase fault-injection study; no run data)", "seeds": seeds,
            "per_check": per_check,
            "battery": {"fault_types": ftypes, "caught_by_intended_check": by_int,
                        "caught_by_intended": [len(by_int), len(ftypes)],
                        "caught_by_intended_cp95": cp(len(by_int), len(ftypes)),
                        "caught_by_any_check": [len(by_any), len(ftypes)],
                        "controls_passing_every_check": [len(ctrl_all), len(controls)],
                        "controls_cp95": cp(len(ctrl_all), len(controls)),
                        "F_listed": _F(allrows), "F_first_written": _F(allfirst)},
            "conventional": conventional,
            "matrix_columns": ["type", "severity", "intended", "predicted"] + (cols if have_conv else list(C.CHECKS)),
            "matrix_rejection_rates": matrix, "subchecks_by_cell": sub}


def _fmt_ci(ci):
    return "-" if ci[0] is None else "%.2f to %.2f" % tuple(ci)


def _fmt_F(f):
    if f is None:
        return "-"
    at = "; ".join("%s %s %d/%d" % tuple(x) for x in f["cells_at_min"])
    return "%.2f (lowest cell: %s; its CP 95%% %s; %d cells)" % (f["F"], at, _fmt_ci(f["cp95_at_min"]), f["n_cells"])


def summary_lines(st):
    out = [st["label"], "Seeds: %s. Unit: a fault type (every listed cell must be flagged on every seed); a control "
           "type (it must pass on every seed). A check rejects a cell when it reads FAIL or REVIEW. F(C) is the "
           "smallest per-cell rejection share over the class; the class for a check is every cell the suite lists "
           "for it, at every listed severity. F as first written puts F11 under check 3, where it was written. "
           "Intervals: Clopper-Pearson 95%%. All variants come from one pipeline, so these describe this suite, not "
           "a population of pipelines." % ", ".join(st["seeds"]), ""]
    for k, r in st["per_check"].items():
        out.append("%s: sensitivity %d/%d (%s), specificity %d/%d (%s), worst control rejection %s" % (
            k, r["sensitivity"][0], r["sensitivity"][1], _fmt_ci(r["sensitivity_cp95"]), r["specificity"][0],
            r["specificity"][1], _fmt_ci(r["specificity_cp95"]),
            "-" if r["max_control_rejection"] is None else "%.2f" % r["max_control_rejection"]))
        out.append("  F over every listed cell = %s" % _fmt_F(r["F_listed"]))
        if r["F_first_written"] != r["F_listed"]:
            out.append("  F over the class as first written = %s" % _fmt_F(r["F_first_written"]))
        for c in r["cells"] + r["cells_first_written_elsewhere_now"]:
            out.append("    %-4s %-10s predicted %-8s rejected %d/%d (%.2f, CP 95%% %s)%s" % (
                c["type"], c["severity"], c["predicted"], c["k"], c["n"], c["share"], _fmt_ci(c["cp95"]),
                "" if c in r["cells"] else "  [first written for this check; now under another]"))
    b = st["battery"]
    out += ["", "Battery: fault types caught by their intended check %d/%d (%s); by any check %d/%d; controls "
            "passing every check %d/%d (%s)" % (
                b["caught_by_intended"][0], b["caught_by_intended"][1], _fmt_ci(b["caught_by_intended_cp95"]),
                b["caught_by_any_check"][0], b["caught_by_any_check"][1], b["controls_passing_every_check"][0],
                b["controls_passing_every_check"][1], _fmt_ci(b["controls_cp95"])),
            "  F over every fault cell with its intended check = %s" % _fmt_F(b["F_listed"]),
            "  F over every fault cell with the check it was first written for = %s" % _fmt_F(b["F_first_written"])]
    cv = st.get("conventional")
    if cv:
        out += ["", "FR's conventional checks on the same cells (reproduction: the target's alarms, threshold, TP, FP "
                "and n equal the registered pipeline's for the detector it declares; FPI: the future-prefix test)"]
        for which in ("reproduction", "fpi", "either"):
            r = cv[which]
            out.append("  %s: fault types caught %d/%d (%s) %s; controls rejected %s" % (
                which, r["sensitivity"][0], r["sensitivity"][1], _fmt_ci(r["sensitivity_cp95"]),
                ", ".join(r["types_caught"]) or "none", ", ".join(r["controls_rejected"]) or "none"))
        out.append("  reproduction has no reference for fault types %s and controls %s" % (
            ", ".join(cv["reproduction"]["types_without_reference"]) or "none",
            ", ".join(cv["reproduction"]["controls_without_reference"]) or "none"))
        inc = cv["incremental"]
        out.append("  C19 over conventional: caught by C19 only %s; caught by conventional only %s; valid controls "
                   "C19 passes but conventional rejects %s; controls C19 rejects but conventional passes %s" % tuple(
                       ", ".join(inc[k]) or "none" for k in ("caught_by_c19_not_conventional",
                                                             "caught_by_conventional_not_c19",
                                                             "controls_passing_c19_rejected_by_conventional",
                                                             "controls_rejected_by_c19_passing_conventional")))
    out += ["", "Rejection share by check (rows: cells; columns: %s)" % ", ".join(st["matrix_columns"][4:])]
    for row in st["matrix_rejection_rates"]:
        out.append("  %-4s %-10s %-9s %s" % (row[0], row[1], row[3],
                                              "  ".join("  -  " if v is None else "%.2f" % v for v in row[4:])))
    return out


def run_suite(out_dir, seeds=SUITE_SEEDS, seal_seed=None, seeds_per_task=None, log=print, variant_filter=None,
              cache_fn=None, code_freeze=None):
    """The blinded study. Order: the code checked against its freeze file (when given), seal (key and commitment
    written, guard armed), battery on every seed, verdicts and their commitment written, then unseal and summarize.
    Returns the summary. cache_fn(seed), tests only, supplies a prebuilt synthetic cache."""
    out_dir = Path(out_dir)
    h0 = code_hashes()
    if code_freeze is not None:
        check_code_freeze(code_freeze, h0)
    out_dir.mkdir(parents=True, exist_ok=True)
    V = variants()
    if variant_filter is not None:
        V = [v for v in V if variant_filter(v)]
    blinded, key_sha = seal(V, out_dir, seed=seal_seed,
                            extra={"code_sha256_lf": h0, "data_params": data_params(), "seeds": [int(s) for s in seeds],
                                   "seeds_per_task": seeds_per_task})
    n_attempts = len(GUARD["attempts"])
    verdicts = {"c19_verdicts": "v2", "label": "SYNTHETIC (C19 design phase)", "seeds": [int(s) for s in seeds],
                "key_sha256_lf": key_sha, "params": params(), "code_sha256_lf_at_seal": h0,
                "variants": {vid: {} for vid, _ in blinded}}
    refs_wanted = sorted({tuple(bt.reference) for _, bt in blinded if bt.reference is not None})
    for s in seeds:
        log("suite seed %d: building the synthetic cache" % s)
        cache = suite_cache(s, seeds_per_task=seeds_per_task) if cache_fn is None else cache_fn(s)
        ds = C.Dataset(cache, token_seed=int(s))
        refs = {r: C.reference_eval(ds, *r) for r in refs_wanted}
        for vid, bt in blinded:
            verdicts["variants"][vid][str(s)] = C.run_checks(bt, ds, references=refs)
            log("  %s: %s" % (vid, " ".join(v["verdict"][0] for v in verdicts["variants"][vid][str(s)].values())))
    verdicts["key_open_attempts_during_battery"] = len(GUARD["attempts"]) - n_attempts
    h1 = code_hashes()
    verdicts["code_sha256_lf_at_end"] = h1
    verdicts["code_unchanged_during_run"] = h1 == h0
    _write_json(out_dir / VERDICTS, verdicts)
    _commit(out_dir / VERDICTS, out_dir / VERDICTS_SHA, "LF SHA-256 of verdicts.json, written before the key was read")
    key = unseal(out_dir)
    st = summarize(key, verdicts)
    st["key_open_attempts_during_battery"] = verdicts["key_open_attempts_during_battery"]
    st["code_unchanged_during_run"] = verdicts["code_unchanged_during_run"]
    st["code_freeze_checked"] = code_freeze is not None
    st["data_params"] = key.get("data_params")
    _write_json(out_dir / "suite.json", st)
    L.write_text(out_dir / "suite.txt", "\n".join(summary_lines(st)) + "\n")
    return st


def params():
    """The battery's parameters (written to verdicts.json; nothing here names or describes a variant)."""
    return {"PERM_N": C.PERM_N, "PERM_SEED": C.PERM_SEED, "PERM_TOL": C.PERM_TOL, "PROXY_RHO": C.PROXY_RHO,
            "PROXY_MIN_STEPS": C.PROXY_MIN_STEPS, "CONFIG_SEEDS": list(C.CONFIG_SEEDS),
            "ORACLE_NOISE_SEED": C.ORACLE_NOISE_SEED, "TEMPORAL_PAIRS": C.TEMPORAL_PAIRS, "PROV_SEED": C.PROV_SEED,
            "CHECK3_STATISTIC": "pair_D"}


def data_params():
    """The synthetic data's parameters (written to the sealed key and to suite.json, not to verdicts.json, since
    ECHO ties a channel to a noise level)."""
    return {"EFFECT": EFFECT, "GAP_RATE": GAP_RATE, "GAP_SEED": GAP_SEED, "ECHO": [list(e) for e in ECHO]}
