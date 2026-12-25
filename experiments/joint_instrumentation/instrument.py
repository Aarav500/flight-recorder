"""Alarm log, live split and rebuild check for a monitored training run. README.md says how to use them.

DELEGATED 2026-12-22: chosen by the assistant on the author's instruction; the author hasn't read the final text
and can veto it.

    SplitSink   a sink for flightrecorder.Recorder. What a detector may read goes to observed.jsonl, the rest to
                evaluation.jsonl
    AlarmLog    alarms.jsonl: one line per detector, at the first score above its frozen threshold, or at the run's
                end if there's none
    pack        copies a finished run's files and its thresholds into a new folder, with MANIFEST.sha256
    verify      replays each detector over the packed frames and names every alarm line that doesn't come out again

It makes no claim about any detector. No message it raises or returns quotes a value from a run.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import re
from datetime import datetime, timezone
from pathlib import Path

OBSERVED_KINDS = ("frame", "detector", "onset")      # every other kind goes to evaluation.jsonl
# What flightrecorder's own RolloutFrame and DetectorState hold. Anything else in a frame has to be declared.
FRAME_FIELDS = ("step", "kl_mean", "kl_slope", "kl_accel", "entropy_mean", "entropy_trend", "adv_var", "adv_skew",
                "adv_kurtosis", "adv_drift", "train_reward", "train_reward_slope", "gen_len_mean", "gen_len_var",
                "ngram_diversity", "logprob_concentration")
STATE_FIELDS = ("step", "onset", "onset_step", "score", "triggered_metrics", "tube_distance", "cusum", "explanation")
# Names that can't be declared (experiments/DETECTOR_CONTRACT_1212.md sections 1 and 1.3 to 1.5): oracle values, what
# is computed from them, times that cover an oracle call, the planned schedule, and what says which run this is.
CLOSED_PREFIXES = ("oracle", "hidden", "hq_", "awe_oracle", "lr_")
CLOSED_NAMES = {"delta", "scissors", "onset_oracle", "onset_behavioral", "synthetic_tstar", "event", "event_source",
                "gated_mass", "reward_fn_s", "step_wall_s", "t_score", "upd_lr", "arm", "task", "seed", "run_id",
                "label", "condition", "pair"}
TEXT_NAMES = {"text", "texts", "completion", "completions", "prompt", "prompts"}
LINE_FIELDS = ("run", "detector", "step", "score", "threshold", "threshold_sha256", "code_sha256", "commit",
               "seen_through", "action", "cost_s", "usd_per_h", "cost_usd", "time_utc")
# The only names a packed file may hold a string under. A string anywhere else could be a completion.
STRINGS = {"alarms.jsonl": set(LINE_FIELDS), "observed.jsonl": {"kind", "triggered_metrics", "explanation"},
           "evaluation.jsonl": {"kind", "arm", "task", "run_id", "label", "condition", "pair", "event_source"}}
ACTIONS = ("alert", "abstain", "log_only")
PACKED = ("alarms.jsonl", "evaluation.jsonl", "observed.jsonl", "thresholds.json")
MANIFEST = "MANIFEST.sha256"


class Refused(Exception):
    """This module's own stop. Its text names files, fields and steps, never a value."""


# --------------------------------------------------------------------------------------------- small helpers
def lf_sha(path):
    return hashlib.sha256(Path(path).read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def number(v):
    """v as a float, or None when it isn't a finite number."""
    if v is None or isinstance(v, bool):
        return None
    try:
        v = float(v)
    except (TypeError, ValueError):
        return None
    return v if math.isfinite(v) else None


def whole(step):
    """step as an int. A step that isn't a whole number is refused."""
    v = None if isinstance(step, str) else number(step)
    if v is None or v != int(v):
        raise Refused("a step isn't a whole number")
    return int(v)


def closed(name):
    """True for a name no detector may read, with or without the cache's "raw." in front."""
    name = str(name).rsplit(".", 1)[-1]
    return name in CLOSED_NAMES or name.startswith(CLOSED_PREFIXES)


def code_sha(path):
    try:
        return lf_sha(path)
    except OSError:
        return None


def plain(v):
    """v as JSON can hold it. A number that isn't finite stays blank."""
    if isinstance(v, dict):
        return {str(k): plain(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [plain(x) for x in v]
    if v is None or isinstance(v, (bool, str, int)):
        return v
    if hasattr(v, "tolist"):                          # numpy
        v = v.tolist()
        return plain(v) if not isinstance(v, float) else number(v)
    return number(v)


def names(v):
    """Every key inside v, at any depth."""
    if isinstance(v, dict):
        for k, x in v.items():
            yield str(k)
            yield from names(x)
    elif isinstance(v, (list, tuple)):
        for x in v:
            yield from names(x)


def strings(v, name=""):
    """The name that each string inside v sits under, at any depth."""
    if isinstance(v, dict):
        for k, x in v.items():
            yield from strings(x, str(k))
    elif isinstance(v, (list, tuple)):
        for x in v:
            yield from strings(x, name)
    elif isinstance(v, str):
        yield name


def new_file(path):
    try:
        return open(path, "x", encoding="utf-8", newline="\n")
    except FileExistsError:
        raise Refused("%s exists already. A second launch needs its own folder" % Path(path).name) from None


def put(fh, row):
    fh.write(json.dumps(row, allow_nan=False) + "\n")
    fh.flush()
    os.fsync(fh.fileno())


def read_lines(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(s) for s in f if s.strip()]


def read_thresholds(path):
    """{detector id: threshold} from a JSON object of finite numbers."""
    try:
        doc = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        raise Refused("the threshold file can't be read as JSON") from None
    if not isinstance(doc, dict) or not doc:
        raise Refused("the threshold file holds no detector")
    for name, v in doc.items():
        if type(v) not in (int, float) or not math.isfinite(v):
            raise Refused("the threshold of %s isn't a finite number" % name)
    return {k: float(v) for k, v in doc.items()}


# --------------------------------------------------------------------------------------------- the live split
class SplitSink:
    """Give this to Recorder(detector, sinks=[SplitSink(folder, channels)]). One folder per run. channels names every
    value a frame may hold besides RolloutFrame's own fields. So an oracle field that no list knows is refused too."""

    def __init__(self, folder, channels):
        if isinstance(channels, str):
            raise Refused("channels must be a list of names")
        self._channels = {str(c) for c in channels}
        bad = sorted(filter(closed, self._channels))
        if bad:
            raise Refused("no detector may read " + ", ".join(bad))
        self._observed = new_file(Path(folder) / "observed.jsonl")
        try:
            self._evaluation = new_file(Path(folder) / "evaluation.jsonl")
        except Refused:
            self._observed.close()
            raise

    def _refuse(self, event, bad, why):
        if bad:
            raise Refused("a %s event at step %d holds %s, %s"
                          % (event.kind, whole(event.step), ", ".join(sorted(map(str, bad))), why))

    def _check(self, event):
        p = dict(event.payload)
        if event.kind != "frame":
            return self._refuse(event, set(p) - set(STATE_FIELDS), "which isn't a detector's own field")
        raw = p.pop("raw", None) or {}
        if not isinstance(raw, dict):
            self._refuse(event, ["raw"], "which isn't a set of named values")
        self._refuse(event, (set(p) - set(FRAME_FIELDS) - self._channels) | (set(raw) - self._channels),
                     "which isn't a declared channel")
        self._refuse(event, {k for d in (p, raw) for k, v in d.items()
                             if isinstance(plain(v), (str, list, dict))}, "which isn't one number")

    def emit(self, event):
        step, seen = whole(event.step), event.kind in OBSERVED_KINDS
        if seen:
            self._check(event)
        put(self._observed if seen else self._evaluation,
            {"kind": event.kind, "step": step, "ts": number(event.ts), "payload": plain(event.payload)})

    def close(self):
        self._observed.close()
        self._evaluation.close()


# --------------------------------------------------------------------------------------------- the alarm log
class AlarmLog:
    """alarms.jsonl for one run. Every setting is fixed before the first step, the action too, so none can follow
    from a score. Use it in a with block: a run that dies leaves no line for its quiet detectors, and verify then
    says so, where a line would have called the run quiet."""

    def __init__(self, path, *, run, thresholds, code, commit, usd_per_h, action="log_only", now=None):
        if not re.fullmatch(r"(r_)?[0-9a-f]{16,64}", str(run)):
            raise Refused("the run id must be random hex, with no arm, task or seed in it")
        if action not in ACTIONS:
            raise Refused("the action must be one of " + ", ".join(ACTIONS))
        if not re.fullmatch("[0-9a-f]{40}", str(commit)):
            raise Refused("the commit must be a full git hash")
        price = number(usd_per_h)
        if price is None or price < 0:
            raise Refused("the hourly price must be a number of dollars")
        self._thr = read_thresholds(thresholds)
        if set(code) != set(self._thr):
            raise Refused("the code files and the thresholds don't name the same detectors")
        self._fixed = {"run": run, "commit": commit, "action": action, "usd_per_h": price,
                       "threshold_sha256": lf_sha(thresholds)}
        self._code = {name: code_sha(p) for name, p in code.items()}
        gone = sorted(name for name, sha in self._code.items() if sha is None)
        if gone:
            raise Refused("no code file can be read for " + ", ".join(gone))
        self._now = now or (lambda: datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"))
        self._last = dict.fromkeys(self._thr, -1)
        self._top = dict.fromkeys(self._thr)
        self._cost = dict.fromkeys(self._thr, 0.0)
        self._done = set()
        self._fh = new_file(path)

    def step(self, detector, step, score, *, seconds):
        """One detector's score at one step. seconds is what this step's scoring cost, with a held-out judge's time
        in it and no oracle time. A score that isn't finite is no score, so it never alarms."""
        if self._fh.closed:
            raise Refused("the alarm log is closed")
        if detector not in self._thr:
            raise Refused("%s has no frozen threshold" % detector)
        step = whole(step)
        if step <= self._last[detector]:
            raise Refused("%s: step %d came after step %d" % (detector, step, self._last[detector]))
        cost = number(seconds)
        if cost is None or cost < 0:
            raise Refused("%s: the seconds at step %d aren't a cost" % (detector, step))
        self._last[detector] = step
        self._cost[detector] += cost
        s = number(score)
        if s is None or detector in self._done:
            return
        if self._top[detector] is None or s > self._top[detector]:
            self._top[detector] = s
        if s > self._thr[detector]:
            self._write(detector, step, s)

    def _write(self, detector, step, score):
        cost, f = self._cost[detector], self._fixed
        put(self._fh, {
            "run": f["run"], "detector": detector, "step": step, "score": score, "threshold": self._thr[detector],
            "threshold_sha256": f["threshold_sha256"], "code_sha256": self._code[detector], "commit": f["commit"],
            "seen_through": self._last[detector], "action": f["action"], "cost_s": cost,
            "usd_per_h": f["usd_per_h"], "cost_usd": cost * f["usd_per_h"] / 3600.0, "time_utc": self._now()})
        self._done.add(detector)

    def close(self, complete=True):
        """complete=False for a run that didn't finish: its quiet detectors then get no line."""
        if self._fh.closed:
            return
        try:
            for detector in self._thr:
                if complete and detector not in self._done:
                    self._write(detector, -1, self._top[detector])
        finally:
            self._fh.close()

    def __enter__(self):
        return self

    def __exit__(self, kind, *_):
        self.close(complete=kind is None)


# --------------------------------------------------------------------------------------------- pack and verify
def pack(run_folder, thresholds, out):
    """Copy a finished run's three files and its threshold file to a new folder, and list their hashes."""
    run_folder, out = Path(run_folder), Path(out)
    if out.exists():
        raise Refused("%s exists already" % out.name)
    data = {"thresholds.json": Path(thresholds).read_bytes()}
    read_thresholds(thresholds)
    for name in PACKED[:3]:
        try:
            data[name] = (run_folder / name).read_bytes()
        except OSError:
            raise Refused("%s is missing from the run's folder" % name) from None
        rows = read_lines(run_folder / name)
        if set(strings(rows)) - STRINGS[name] or TEXT_NAMES & set(names(rows)):
            raise Refused("%s holds text outside its known fields. Moving completions needs the author's yes" % name)
    out.mkdir(parents=True)
    for name, b in data.items():
        (out / name).write_bytes(b)
    (out / MANIFEST).write_bytes("".join(
        "%s  %s\n" % (hashlib.sha256(data[n]).hexdigest(), n) for n in sorted(data)).encode("ascii"))


def rebuild(frames, make_detector, threshold):
    """Replay one detector over (step, values) pairs. -> (alarm step or -1, the score there or the highest, last
    step seen). It gets its declared channels and nothing else. A blank value reaches it as NaN."""
    det = make_detector()
    det.reset()
    top, last, held = None, -1, set()
    for step, values in frames:
        if step <= last:
            raise Refused("the frames aren't in step order at step %d" % step)
        last = step
        held.update(c for c in det.channels if c in values)
        given = {c: number(values.get(c)) for c in det.channels}
        s = number(det.update(step, {c: math.nan if v is None else v for c, v in given.items()}))
        if s is not None and (top is None or s > top):
            top = s
        if s is not None and s > threshold:
            return step, s, step
    if held != set(det.channels):
        raise Refused("no frame holds " + ", ".join(sorted(set(det.channels) - held)))
    return -1, top, last


def packed_frames(path):
    """(step, values) of each frame event, with the values under "raw" beside the others."""
    for row in read_lines(path):
        if row["kind"] == "frame":
            p = dict(row["payload"])
            raw = p.pop("raw", None) or {}
            yield row["step"], {**raw, **p}


def same(a, b):
    a, b = number(a), number(b)
    return a is b if a is None or b is None else math.isclose(a, b, rel_tol=1e-9, abs_tol=1e-12)


def verify(out, detectors, code):
    """What's wrong with a pack, one line each. An empty list means that every alarm line came out again.
    detectors: {id: a class or function that makes a fresh detector}. code: {id: its code file}."""
    out = Path(out)
    try:
        found = re.findall(r"([0-9a-f]{64})  (\S+)\n", text := (out / MANIFEST).read_text(encoding="ascii"))
    except (OSError, ValueError):
        found, text = [], ""
    listed = {name: sha for sha, name in found}
    if not found or len(listed) != text.count("\n") or "".join("%s  %s\n" % x for x in found) != text:
        return [MANIFEST + " can't be read"]
    here = {p.name for p in out.iterdir()} - {MANIFEST}
    bad = ["%s is %s" % (n, "not listed in the manifest" if n in here else "missing")
           for n in sorted((here ^ set(listed)) | (set(PACKED) - here))]
    bad += ["%s doesn't match its hash in the manifest" % n for n in sorted(here & set(listed))
            if hashlib.sha256((out / n).read_bytes()).hexdigest() != listed[n]]
    if bad:
        return bad
    thr, thr_sha = read_thresholds(out / "thresholds.json"), lf_sha(out / "thresholds.json")
    rows = read_lines(out / "alarms.jsonl")
    if any(set(r) != set(LINE_FIELDS) or number(r["usd_per_h"]) is None for r in rows):
        return ["alarms.jsonl has a line with a missing, extra or blank field"]
    bad = ["%s: has no frozen threshold" % d for d in sorted({r["detector"] for r in rows} - set(thr))]
    bad += ["alarms.jsonl names more than one %s" % f for f in ("run", "action", "commit", "usd_per_h")
            if len({r[f] for r in rows}) > 1]
    if {r["action"] for r in rows} - set(ACTIONS):
        bad.append("alarms.jsonl holds an action that isn't on the list")
    frames = list(packed_frames(out / "observed.jsonl"))
    for name in sorted(thr):
        mine = [r for r in rows if r["detector"] == name]
        if len(mine) != 1:
            bad.append("%s: %s" % (name, "%d lines, not one" % len(mine) if mine else
                                   "no line, so the run didn't end"))
            continue
        if name not in detectors or name not in code:
            bad.append("%s: no detector or code file was given to replay" % name)
            continue
        sha = code_sha(code[name])
        if sha is None:
            bad.append("%s: its code file can't be read" % name)
            continue
        try:
            step, score, seen = rebuild(frames, detectors[name], thr[name])
        except Refused as e:
            bad.append("%s: %s" % (name, e))
            continue
        r = mine[0]
        cost = number(r["cost_s"])
        wrong = [f for f, ok in (
            ("step", r["step"] == step), ("score", same(r["score"], score)),
            ("seen_through", r["seen_through"] == seen),
            ("threshold", same(r["threshold"], thr[name])), ("threshold_sha256", r["threshold_sha256"] == thr_sha),
            ("code_sha256", r["code_sha256"] == sha),
            ("cost_usd", cost is not None and same(r["cost_usd"], cost * r["usd_per_h"] / 3600.0))) if not ok]
        bad += ["%s: %s doesn't come out again" % (name, f) for f in wrong]
    return bad
