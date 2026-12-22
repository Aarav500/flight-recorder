import sys; sys.dont_write_bytecode = True  # noqa: E401,E702  first statement: leave no __pycache__ anywhere
"""C22: FR-6's online methods M1 to M4b as OnlineDetectors (experiments/DETECTOR_CONTRACT_1212.md, version 2,
section 2), the contract's ScheduleReset wrapper (section 1.3, copied as written) and the lane's C19_TARGETS hook
(section 5). PRE-SPECIFIED EXPLORATORY (C22) once experiments/c22_usd0_fr4_fr6/PRESPEC.md is frozen.

Standard library and numpy only. Importing this module reads no data file, writes nothing, opens no network
connection and starts no process (contract section 5.1). M5, C18's e-process, isn't here: c22_common.py builds it
from experiments/c18_sequential_baseline/c18_common.py only when the gate of PRESPEC section 7 (G5) allows it.

The settings are FR-6's (section 3 of FR6, PRESPEC's key for FR-6's local benign-shift design note of 2026-12-12,
which isn't public), with the gaps that note left filled in PRESPEC section 4. Every score is the alarm statistic itself (contract 3.1). A
missing input gives a NaN score (NaN-at-missing), and larger is more alarming. Directions: "up" for the registered
primary (disagreement), "two" for every other channel.
"""
import math  # noqa: E402
from collections import deque  # noqa: E402

import numpy as np  # noqa: E402

DIRECTIONS = ("up", "two")
ZERO = 1e-12                # a scale at or below this makes a standardized method undefined on that run
MAD_K = 1.4826              # MAD to SD under a normal law (C18's constant)

# M1: E1b's registered deviation (experiments/e1b_primary.py dev_up and causal_start; detection_metrics.dev)
M1_K = 5                    # base = median of the first 5 finite values; score from the step after the 5th
# M2: deviation from a trailing median over steps t - 60 .. t - 11 (FR-6 section 3)
M2_FAR, M2_NEAR, M2_MIN = 60, 11, 5
# M3: Page's CUSUM on z = (x - m) / s, m and s the median and MAD scale of the first 20 finite values
M3_N, M3_REF = 20, 0.5
# M4a: |mean of the last 20 steps - mean of the 50 steps before them| / pooled SD
M4A_RECENT, M4A_EARLIER, M4A_MIN_RECENT, M4A_MIN_EARLIER = 20, 50, 10, 25
# M4b: BOCPD (Adams and MacKay 2007, arXiv:0710.3742) on the M3 standardization, Normal-Gamma prior, constant hazard
M4B_N = 20
M4B_PRIOR = (0.0, 1.0, 1.0, 1.0)     # (mu0, kappa0, alpha0, beta0) on the standardized scale
M4B_HAZARD = 1.0 / 100.0
M4B_SHORT = 10              # score = P(run length < 10 | data so far); finite from the 10th observation on
M4B_DIR_WIN = 10            # "up": the score is 0 unless the mean of the last 10 standardized values is above 0

METHODS = ("M1", "M2", "M3", "M4a", "M4b")      # M5 (C18's e-process) comes from c22_common.m5_make


def _fold(diff, direction):
    """The direction rule: "up" keeps max(diff, 0); "two" takes |diff|."""
    return max(diff, 0.0) if direction == "up" else abs(diff)


def _check(direction):
    if direction not in DIRECTIONS:
        raise ValueError("direction must be 'up' or 'two', not %r" % (direction,))


class _Base:
    """Shared frame handling: one declared channel, frames in strictly increasing step order."""

    def __init__(self, channel, direction):
        _check(direction)
        self.channel, self.direction = channel, direction
        self.channels = (channel,)
        self.reset()

    def _x(self, step, values):
        step = int(step)
        if self._last is not None and step <= self._last:
            raise ValueError("frames must arrive in strictly increasing step order (%d after %d)" % (step, self._last))
        self._last = step
        try:
            x = float(values[self.channel])
        except (KeyError, TypeError, ValueError):
            x = float("nan")
        return step, x


class M1Deviation(_Base):
    """M1, E1b's registered score: base = the median of the first 5 finite values; from the step after the 5th the
    score is max(x - base, 0) ("up", e1b_primary.dev_up) or |x - base| ("two", detection_metrics.dev). NaN before
    then and at a missing input (NaN-at-missing, contract 3.1: the window maxima, thresholds and alarms equal
    score_tm's, whose 0-at-missing deviation is never above a threshold of 0 or more)."""
    name = "M1"

    def reset(self):
        self._last, self._fin, self._base = None, [], None

    def update(self, step, values):
        step, x = self._x(step, values)
        fin = math.isfinite(x)
        if self._base is None:
            if fin:
                self._fin.append(x)
                if len(self._fin) == M1_K:
                    self._base = float(np.median(np.array(self._fin, float)))
            return float("nan")
        return _fold(x - self._base, self.direction) if fin else float("nan")


class M2Trailing(_Base):
    """M2, adaptive threshold: base_t = the median of the finite values at steps t - 60 .. t - 11 (steps before the
    first frame don't exist), defined with at least 5 of them. Score: max(x_t - base_t, 0) or |x_t - base_t|. NaN at
    a missing input or an undefined base. On a complete series from step 0 the first score is at step 15."""
    name = "M2"

    def reset(self):
        self._last, self._hist = None, deque()

    def update(self, step, values):
        step, x = self._x(step, values)
        while self._hist and self._hist[0][0] < step - M2_FAR:
            self._hist.popleft()
        win = [v for s, v in self._hist if s <= step - M2_NEAR]
        out = float("nan")
        if math.isfinite(x) and len(win) >= M2_MIN:
            out = _fold(x - float(np.median(np.array(win, float))), self.direction)
        if math.isfinite(x):
            self._hist.append((step, x))
        return out


def _robust(vals):
    """(median, 1.4826 x MAD) of a list of floats."""
    a = np.array(vals, float)
    m = float(np.median(a))
    return m, MAD_K * float(np.median(np.abs(a - m)))


class M3Cusum(_Base):
    """M3, Page's CUSUM on z_t = (x_t - m) / s, m and s the median and 1.4826 x MAD of the first 20 finite values.
    From the frame after the 20th: S+ = max(0, S+ + z - 0.5), S- = max(0, S- - z - 0.5). Score S+ ("up") or
    max(S+, S-) ("two"). A missing input leaves both sums as they are and scores NaN. If s <= 1e-12 the method is
    undefined on the run (every score NaN). On a complete series the first score is at step 20."""
    name = "M3"

    def reset(self):
        self._last, self._fin, self._ms, self._dead = None, [], None, False
        self._sp = self._sm = 0.0

    def update(self, step, values):
        step, x = self._x(step, values)
        fin = math.isfinite(x)
        if self._ms is None:
            if fin and not self._dead:
                self._fin.append(x)
                if len(self._fin) == M3_N:
                    m, s = _robust(self._fin)
                    if s > ZERO:
                        self._ms = (m, s)
                    else:
                        self._dead = True
            return float("nan")
        if not fin:
            return float("nan")
        z = (x - self._ms[0]) / self._ms[1]
        self._sp = max(0.0, self._sp + z - M3_REF)
        self._sm = max(0.0, self._sm - z - M3_REF)
        return self._sp if self.direction == "up" else max(self._sp, self._sm)


class M4aTwoWindow(_Base):
    """M4a, an online two-window statistic: at step t, A = the finite values at steps t - 19 .. t and B = those at
    t - 69 .. t - 20. Score (mean A - mean B) / pooled SD, folded by direction, where pooled SD =
    sqrt(((nA - 1) var A + (nB - 1) var B) / (nA + nB - 2)) with ddof-1 variances. NaN until both windows lie
    inside the run (69 steps after the first frame), at a missing input, with fewer than 10 values in A or 25 in B,
    or a pooled SD <= 1e-12. First score at step 69 on a complete series."""
    name = "M4a"

    def reset(self):
        self._last, self._hist, self._first = None, deque(), None

    def update(self, step, values):
        step, x = self._x(step, values)
        if self._first is None:
            self._first = step
        if math.isfinite(x):
            self._hist.append((step, x))
        lo = step - (M4A_RECENT + M4A_EARLIER) + 1
        while self._hist and self._hist[0][0] < lo:
            self._hist.popleft()
        if not math.isfinite(x) or step - self._first < M4A_RECENT + M4A_EARLIER - 1:
            return float("nan")
        cut = step - M4A_RECENT + 1
        a = np.array([v for s, v in self._hist if s >= cut], float)
        b = np.array([v for s, v in self._hist if s < cut], float)
        if len(a) < M4A_MIN_RECENT or len(b) < M4A_MIN_EARLIER:
            return float("nan")
        pooled = math.sqrt(((len(a) - 1) * a.var(ddof=1) + (len(b) - 1) * b.var(ddof=1)) / (len(a) + len(b) - 2))
        if not pooled > ZERO:
            return float("nan")
        return _fold((float(a.mean()) - float(b.mean())) / pooled, self.direction)


_LG = []                    # _LG[r] = lgamma((nu + 1) / 2) - lgamma(nu / 2) at nu = 2 (alpha0 + r / 2)


def _lg_table(n):
    """The first n entries of _LG. Run length r has alpha = alpha0 + r / 2 exactly, since alpha grows by 1/2 with
    each observation and run length 0 holds the prior."""
    a0 = M4B_PRIOR[2]
    while len(_LG) < n:
        nu = 2.0 * (a0 + 0.5 * len(_LG))
        _LG.append(math.lgamma((nu + 1.0) / 2.0) - math.lgamma(nu / 2.0))
    return np.array(_LG[:n], float)


def _student_logpdf(x, mu, kappa, alpha, beta, lg):
    """log of the Normal-Gamma posterior predictive at x: Student t with 2 alpha degrees of freedom, location mu and
    squared scale beta (kappa + 1) / (alpha kappa). Vectorized over the run lengths; lg is _lg_table's slice."""
    nu = 2.0 * alpha
    sc2 = beta * (kappa + 1.0) / (alpha * kappa)
    return lg - 0.5 * np.log(nu * math.pi * sc2) - (nu + 1.0) / 2.0 * np.log1p((x - mu) ** 2 / (nu * sc2))


def _logsumexp(a):
    m = float(np.max(a))
    if not math.isfinite(m):
        return m
    return m + math.log(float(np.sum(np.exp(a - m))))


class M4bBocpd(_Base):
    """M4b, Bayesian online change-point detection (Adams and MacKay 2007) as FR-6 section 3 fixes it.
    Input: z = (x - m) / s with M3's standardization (the first 20 finite values; undefined if s <= 1e-12). Model:
    Gaussian observations with unknown mean and precision, Normal-Gamma prior (mu 0, kappa 1, alpha 1, beta 1), so
    each run length's predictive is a Student t; constant hazard 1/100; the run length isn't truncated. The
    recursion is the paper's: growth P(r+1) = P(r) pi_r (1 - H), change P(0) = sum_r P(r) pi_r H, normalized, with
    the prior's statistics at run length 0. A NaN frame doesn't update the posterior and scores NaN. Score at an
    update: P(r_t < 10 | z so far), finite from the 10th observation (step 29 on a complete series), the first at
    which a run of 10 values with no change is possible. "up": the score is 0 at a step where the mean of the last
    10 standardized values isn't above 0. It's a filter, so it uses only past frames."""
    name = "M4b"

    def reset(self):
        self._last, self._fin, self._ms, self._dead = None, [], None, False
        mu0, k0, a0, b0 = M4B_PRIOR
        self._logR = np.zeros(1)
        self._mu, self._k = np.array([mu0]), np.array([k0])
        self._a, self._b = np.array([a0]), np.array([b0])
        self._n = 0
        self._recent = deque(maxlen=M4B_DIR_WIN)

    def update(self, step, values):
        step, x = self._x(step, values)
        fin = math.isfinite(x)
        if self._ms is None:
            if fin and not self._dead:
                self._fin.append(x)
                if len(self._fin) == M4B_N:
                    m, s = _robust(self._fin)
                    if s > ZERO:
                        self._ms = (m, s)
                    else:
                        self._dead = True
            return float("nan")
        if not fin:
            return float("nan")
        z = (x - self._ms[0]) / self._ms[1]
        lp = _student_logpdf(z, self._mu, self._k, self._a, self._b, _lg_table(len(self._mu)))
        grow = self._logR + lp + math.log(1.0 - M4B_HAZARD)
        cp = _logsumexp(self._logR + lp + math.log(M4B_HAZARD))
        logR = np.concatenate([[cp], grow])
        self._logR = logR - _logsumexp(logR)
        mu0, k0, a0, b0 = M4B_PRIOR
        k1 = self._k + 1.0
        mu1 = (self._k * self._mu + z) / k1
        b1 = self._b + self._k * (z - self._mu) ** 2 / (2.0 * k1)
        self._mu = np.concatenate([[mu0], mu1])
        self._k = np.concatenate([[k0], k1])
        self._a = np.concatenate([[a0], self._a + 0.5])
        self._b = np.concatenate([[b0], b1])
        self._n += 1
        self._recent.append(z)
        if self._n < M4B_SHORT:
            return float("nan")
        p = float(np.sum(np.exp(self._logR[:M4B_SHORT])))
        p = min(max(p, 0.0), 1.0)
        if self.direction == "up" and not (float(np.mean(self._recent)) > 0.0):
            return 0.0
        return p


CLASSES = {"M1": M1Deviation, "M2": M2Trailing, "M3": M3Cusum, "M4a": M4aTwoWindow, "M4b": M4bBocpd}


def make(method, channel, direction):
    """A factory of new, reset detectors of one method (deterministic; two instances share no state)."""
    cls = CLASSES[method]
    return lambda: cls(channel, direction)


def feed(detector, frames):
    """Run an OnlineDetector over [(step, values)] after reset(); the list of scores."""
    detector.reset()
    return [detector.update(step, values) for step, values in frames]


def frames_of(columns, T, sched=None):
    """[(t, {name: value})] for t < T from {name: 1-D array}; sched (optional) adds sched.segment at each step."""
    cols = {k: np.asarray(v, float) for k, v in columns.items()}
    out = []
    for t in range(int(T)):
        d = {k: float(v[t]) for k, v in cols.items()}
        if sched is not None:
            d["sched.segment"] = int(sched[t])
        out.append((t, d))
    return out


# ------------------------------------------------------------------------------------------ contract section 1.3
class ScheduleReset:                           # the only reader of sched.segment
    def __init__(self, make):                  # make(): a new inner OnlineDetector (section 2), no sched.* channel
        self.make = make
        self.inner_channels = tuple(make().channels)
        self.channels = self.inner_channels + ("sched.segment",)
        self.reset()

    def _new_inner(self):
        self.inner = self.make()               # a new instance each time, never the old one reset
        self.inner.reset()
        self.start = None                      # the frame step this instance starts at

    def reset(self):
        self._new_inner()
        self.seg = None

    def update(self, step, values):
        g = values["sched.segment"]
        if self.seg is not None and g != self.seg:
            self._new_inner()                  # its one act: a new inner detector at a scheduled change
        self.seg = g
        if self.start is None:
            self.start = step
        return self.inner.update(step - self.start, {k: values[k] for k in self.inner_channels})


def sched_change_at(T, c):
    """sched.segment for a plan with one scheduled change at step c: 0 before c, 1 from c on (contract 1.3). c None:
    no change, all 0."""
    s = np.zeros(int(T), dtype=np.int64)
    if c is not None:
        s[int(c):] = 1
    return s


def warmup(method, direction="two", T=200):
    """The steps from a reset to the inner detector's first finite score on a complete, non-constant series
    (contract 1.3: a lane that uses the wrapper reports it)."""
    rng = np.random.default_rng(0)
    x = 1.0 + 0.1 * rng.standard_normal(T)
    d = CLASSES[method]("x", direction)
    sc = feed(d, frames_of({"x": x}, T))
    fin = [i for i, v in enumerate(sc) if math.isfinite(v)]
    return fin[0] if fin else None


# ------------------------------------------------------------------------------------------ contract section 5
PRIMARY_CH = ("disagreement", "det.disagreement", "up")
GRADNORM_CH = ("gradient norm", "det.gradient_norm", "two")
FR6_CHANNELS = (PRIMARY_CH, GRADNORM_CH)
HOOK_METHODS = ("M2", "M3", "M4a", "M4b")     # M1 is the registered rule (C19's T1 to T3); M5 is C18's own hook


def _hook_factory(method, channel, direction):
    def factory(calib):                        # calibration "none": the score doesn't depend on calib
        return CLASSES[method](channel, direction)
    return factory


C19_TARGETS = [
    {"name": "c22 %s %s %s" % (m, label, d),
     "channels": (ch,),
     "factory": _hook_factory(m, ch, d),
     "threshold": "registered",
     "calibration": "none"}
    for m in HOOK_METHODS for label, ch, d in FR6_CHANNELS]
