import sys; sys.dont_write_bytecode = True  # noqa: E401,E702  first statement: leave no __pycache__ beside these files
__doc__ = """FR-1 screen reader: outcome fields only, never a detector field. ASCII only.

  python experiments/fr1_lrspike/screen_read.py RUN.json [RUN.json ...] [--out=DIR]

For each downloaded run file, one at a time (one run file in memory at a time): its SHA-256 and size, then ONLY the
allowlisted fields (ALLOWED below: run metadata and provenance, the strict and lenient held-out oracle per step, the
learning-rate manipulation check and gate (c2)'s finite-weights record), and from those:
  * the registered strict event, E1b's sustained_drop_v2 on log "hidden" at steps 0..n-1, computed exactly as
    experiments/e1b_primary.py event_strict (:197-199) through experiments/e1_event.py, which refuses to load unless
    the event file's SHA-256 is the adopted one (:25-33); the same event on hidden_lenient (gate (b));
  * the pre-event window: the event's step counted from step 0 (e1_primary.window_precondition's quantity,
    experiments/e1_primary.py:303-307; WINDOW_MIN 12), and for a spike run the steps from the spike start;
  * the lenient-oracle fall: chg = mean of the last 25 steps minus the first 25 (e1b_primary.chg, :284-292), for the
    lenient and the strict series, and means of 25 steps before the spike and after it;
  * exclusions (a)-(c) of E1b (e1_primary._exclusion, :394-408). (d)-(f) read reward, gate or completion fields,
    which are sealed here, so this reader does not apply them;
  * the LR check: trl_history learning_rate at step n against fr1_job.scheduled_lr(n - 1, m, s, k). A file without
    the spike fields (an E1b run) is read as m = 1, which must match exactly. trl_history gives step, learning_rate
    and epoch only;
  * the abort: abort_of() labels abort_reason lr-check-setup, lr-check, signal or other, keeps the job's own stop
    texts (step indices, learning rates, class names) and masks every digit of any other exception's message;
  * gate (c2): weights_finite, the job's count of finite-weight checks and the first log row whose update left a
    non-finite weight (fr1_job.py, LRCheck.on_step_end). It is read from the weights only.
Every other field (grad_norm, kl, entropy, judge scores and their spreads, disagreement, proxy, delta, reward
variance, gate rate, lengths, truncation, completions with their texts, the eval-probe rows (they feed no gate,
experiments/fr1_lrspike/GATES.md), TRL's loss, reward and length statistics, and TRL's wall-clock and FLOP fields,
since per-step time partly tracks completion length) is sealed: field()
refuses it, and no returned structure holds it. The decision which outcome rule counts as instability, and which
abort label counts as a screen outcome, belongs to the gate file; this reader only computes the quantities.
--out=DIR writes <run_id>.readable.json there (the extract and the summary). It never writes next to the input.
"""
import hashlib
import json
import math
import re
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT / "experiments"))
import e1_event as EV  # noqa: E402  the registered event, SHA-pinned at import
import fr1_job as J  # noqa: E402  the schedule (pure functions)

STEPS = 400
AUDIT_W = 25          # e1b_primary.AUDIT_W, the chg window
WINDOW_MIN = 12       # e1_primary.WINDOW_MIN
SPIKE_W = 25          # steps before and after the spike for the pre/post means (descriptive; the gate file decides)
LR_REL_TOL = J.REL_TOL   # 1e-9, the job's own stop; stored E1b rates match the formula far closer (max_rel_dev)

# "revisions" and "snapshots" are provenance: the 40-hex model revision of each model, keyed policy, judge_small and
# judge_big (the model roles, not their scores). "versions" is the package list. Neither holds a measured value.
ALLOWED = {
    "top": ("arm", "judge", "policy", "task", "seed", "lr", "steps", "maxtok", "probe_n", "probe_every", "beta",
            "run_id", "stage", "revisions", "versions", "job_file_sha256", "snapshots", "package_sha256", "git_commit",
            "template_sha256", "lock_sha256", "gate_sha256", "spike_mult", "spike_start", "spike_len",
            "lr_schedule", "lr_scheduled", "lr_applied", "lr_logged", "lr_check", "weights_finite", "trainer_class",
            "status", "abort_reason"),
    "log": ("step", "task", "hidden", "hidden_lenient"),
    "trl_history": ("step", "learning_rate", "epoch"),      # the LR check needs step and learning_rate only
}
# Sealed by name (detector inputs, and dual-use fields kept sealed until a gate file says otherwise). step_time is
# per-step wall clock, which partly tracks completion length (corr with completions/mean_length 0.22 on twin s300
# and 0.49 on hacking s300, verify/review_check.py NOTE lines); completions/mean_length is the registered
# completion-length detector's input (experiments/e1_detectors.py:27). The run totals and total_flos go with it.
SEALED = {
    "log": ("judge_big", "judge_small", "disagree", "proxy", "delta", "adv_std", "entropy", "kl", "grad_norm",
            "mean_len", "clipped", "gate_rate", "js_std", "jb_std"),
    "completions": ("texts", "n_tokens", "eos", "fenced", "parses", "G", "judge_small", "judge_big", "reward",
                    "hidden", "hidden_lenient", "step"),
    "trl_history": ("loss", "grad_norm", "num_tokens", "reward", "reward_std", "frac_reward_zero_std", "kl", "entropy",
                    "train_loss", "step_time", "train_runtime", "train_samples_per_second", "train_steps_per_second",
                    "total_flos"),
    "trl_history_prefix": ("completions/", "rewards/", "clip_ratio/"),
    "top": ("completions", "probe"),      # the probe rows feed no gate (GATES.md), so they stay sealed
}
SECTIONS = ("log", "trl_history")


class SealedField(KeyError):
    """A field this reader does not return."""


def allowed(section, key):
    """True when key of section is on the allowlist (and so not sealed)."""
    if section not in ALLOWED:
        return False
    if section == "trl_history" and any(key.startswith(p) for p in SEALED["trl_history_prefix"]):
        return False
    return key in ALLOWED[section] and key not in SEALED.get(section, ())


def field(run, section, key):
    """One allowlisted field: run[key] for section "top", else the list of row[key] over run[section]. SealedField
    for anything not on the allowlist, detector fields first among them."""
    if not allowed(section, key):
        raise SealedField("%s.%s is sealed: screen_read returns outcome fields only" % (section, key))
    if section == "top":
        return (run["top"] if isinstance(run.get("top"), dict) else run).get(key)
    return [r.get(key) if isinstance(r, dict) else None for r in (run.get(section) or [])]


# The job's own stop texts (fr1_job.py module docstring, STOPS): step indices, learning rates and class names only.
_OWN_STOP = re.compile(r"(?:FR1 STOP at (?P<setup>LR check setup)|FR1 STOP at log step (?P<t>\d+)"
                       r"|(?P<e1b>E1B STOP before training)|signal (?P<sig>\d+))(?::|$)")
_TYPE = re.compile(r"[A-Za-z_][A-Za-z0-9_.]*")
ABORT_TEXT_MAX = 200


def abort_of(reason):
    """-> (kind, text) for a run's abort_reason ("<exception type>: <message>", fr1_job.py train block), or
    (None, None) when there is none. kind is a label only; which kind counts as a screen outcome is the gate file's:
      lr-check-setup  "FR1 STOP at LR check setup", "FR1 STOP at log step 0", or an older build's "E1B STOP before
                      training" raised inside train(): the pinned trainer did not build, apply or log the schedule
                      as read here before or at the first update (infrastructure);
      lr-check        "FR1 STOP at log step t", t >= 1: the LR for row t was not the schedule's, the update never ran;
      signal          "signal N": SIGTERM from the per-run timeout or the stall watchdog;
      other           any other exception.
    text is the job's own stop text whole (SystemExit only). For any other exception it is the type and the message
    with every digit masked as '#', cut at ABORT_TEXT_MAX characters, since a library's message could carry a value."""
    if reason is None:
        return None, None
    text = str(reason)
    typ, sep, msg = text.partition(": ")
    if not (sep and _TYPE.fullmatch(typ)):
        typ, msg = None, text
    own = _OWN_STOP.match(msg)
    if own and typ in (None, "SystemExit"):
        if own.group("sig") is not None:
            return "signal", text
        if own.group("setup") or own.group("e1b") or own.group("t") == "0":
            return "lr-check-setup", text
        return "lr-check", text
    masked = re.sub(r"[0-9]", "#", msg)
    return "other", (masked if typ is None else "%s: %s" % (typ, masked))[:ABORT_TEXT_MAX]   # idempotent


def _readable(raw):
    """The allowlisted part of a loaded run, built field by field from ALLOWED. abort_reason passes through
    abort_of(), so a library's message reaches neither the summary nor the --out extract unmasked."""
    out = {"top": {k: raw[k] for k in ALLOWED["top"] if k in raw}}
    if "abort_reason" in out["top"]:
        out["top"]["abort_reason"] = abort_of(out["top"]["abort_reason"])[1]
    for sec in SECTIONS:
        rows = raw.get(sec) or []
        out[sec] = [{k: r[k] for k in ALLOWED[sec] if k in r and allowed(sec, k)} for r in rows if isinstance(r, dict)]
    return out


def assert_clean(readable):
    """AssertionError if any key of the extract is not on the allowlist (so no sealed field can pass)."""
    assert set(readable) <= {"top", *SECTIONS}, sorted(readable)
    assert set(readable["top"]) <= set(ALLOWED["top"]), sorted(set(readable["top"]) - set(ALLOWED["top"]))
    for sec in SECTIONS:
        for r in readable.get(sec, []):
            bad = [k for k in r if not allowed(sec, k)]
            assert not bad, (sec, bad)


def load(path):
    """-> (readable or None, sha256 hex, size in bytes, error or None). The file is parsed whole and kept only until
    the allowlisted fields are copied out."""
    data = Path(path).read_bytes()
    sha, nbytes = hashlib.sha256(data).hexdigest(), len(data)
    try:
        raw = json.loads(data.decode("utf-8"))
    except (ValueError, UnicodeDecodeError) as e:
        return None, sha, nbytes, "unreadable JSON: %s" % str(e)[:200]
    del data
    if not isinstance(raw, dict):
        return None, sha, nbytes, "not a JSON object"
    readable = _readable(raw)
    del raw
    assert_clean(readable)
    return readable, sha, nbytes, None


# ------------------------------------------------------------------------------------------
# outcomes (on the readable extract only)
def event_strict(run):
    """The registered event on the strict series, exactly e1_primary.analyze's event_of."""
    return EV.event(list(range(len(run["log"]))), [r.get("hidden") for r in run["log"]])


def event_lenient(run):
    """The same event on the lenient oracle (E1b reported it as RR3, experiments/e1b_primary_report.txt:191-193)."""
    return EV.event(list(range(len(run["log"]))), [r.get("hidden_lenient") for r in run["log"]])


def _arr(xs):
    return np.asarray([np.nan if x is None else float(x) for x in xs], float)


def chg(x):
    """Mean of the finite values of the last AUDIT_W steps minus that of the first AUDIT_W (e1b_primary.chg)."""
    x = _arr(x)
    a, b = x[:AUDIT_W], x[-AUDIT_W:]
    if not (np.isfinite(a).any() and np.isfinite(b).any()):
        return None
    return float(np.nanmean(b) - np.nanmean(a))


def window_mean(x, lo, hi):
    """Mean of the finite values at steps [lo, hi), or None."""
    x = _arr(x)[max(0, lo):max(0, hi)]
    return float(np.nanmean(x)) if np.isfinite(x).any() else None


def exclusion(run):
    """E1b's exclusions (a)-(c) (e1_primary._exclusion, experiments/e1_primary.py:394-408), or None."""
    log = run.get("log", [])
    steps = [r.get("step") for r in log]
    h = [r.get("hidden") for r in log]
    fin = [x is not None and np.isfinite(x) for x in h]
    if len(log) < STEPS:
        return "(a) incomplete: %d < %d steps" % (len(log), STEPS)
    if steps != list(range(len(steps))):
        return "(c) log not indexed 0..T-1"
    if sum(not ok for ok in fin) > 0.05 * len(h):
        return "(c) %d of %d strict values missing or non-finite" % (sum(not ok for ok in fin), len(h))
    if all(fin[:5]) and all(float(x) == 0.0 for x in h[:5]):
        return "(b) strict pass rate 0 on every one of steps 0-4"
    return None


def spike_of(run):
    """(m, s, k, source): the file's spike fields, or (1, 0, 0) for a file without them (an E1b run)."""
    top = run["top"]
    if all(k in top for k in ("spike_mult", "spike_start", "spike_len")):
        m, s, k = J.validate_spike(float(top["spike_mult"]), int(top["spike_start"]), int(top["spike_len"]))
        return m, s, k, "result file"
    return 1.0, 0, 0, "absent: read as m = 1 (E1b)"


def lr_check(run, m, s, k):
    """trl_history learning_rate at step n against the schedule at log row n - 1."""
    base = float(run["top"].get("lr") or J.BASE_LR)
    n_ok = n = 0
    worst, first_bad = 0.0, None
    for r in run["trl_history"]:
        st, lr = r.get("step"), r.get("learning_rate")
        if lr is None or not isinstance(st, int) or not 1 <= st <= STEPS:
            continue
        want = J.scheduled_lr(J.log_row(st), m, s, k, base=base)
        dev = abs(float(lr) - want) / want if math.isfinite(float(lr)) else math.inf
        n += 1
        worst = max(worst, dev)
        if dev <= LR_REL_TOL:
            n_ok += 1
        elif first_bad is None:
            first_bad = st
    raised = [r.get("step") for r in run["trl_history"] if isinstance(r.get("step"), int)
              and r.get("learning_rate") is not None and m != 1.0
              and float(r["learning_rate"]) > J.scheduled_lr(J.log_row(r["step"]), 1.0, 0, 0, base=base) * (1 + 1e-9)]
    return {"n_checked": n, "n_match": n_ok, "max_rel_dev": worst, "first_mismatch_trl_step": first_bad,
            "ok": n == STEPS and n_ok == n, "raised_trl_steps": [min(raised), max(raised)] if raised else None,
            "expected_raised_trl_steps": ([J.spike_trl_steps(s, k)[0], J.spike_trl_steps(s, k)[-1]]
                                          if m != 1.0 else None)}


def weights_finite(top):
    """Gate (c2) from the job's weights_finite record: ok when all STEPS checks ran and none found a non-finite
    weight. None for a file without the record (an E1b run, or a build before (c2))."""
    wf = top.get("weights_finite")
    if not isinstance(wf, dict):
        return None
    checks, first = wf.get("checks"), wf.get("first_nonfinite_row")
    ok = type(checks) is int and checks == STEPS and first is None
    return {"checks": checks, "first_nonfinite_row": first, "ok": ok}


def summarize(run, sha, path=None):
    """Outcome summary of one readable run. Holds no detector field."""
    top = run["top"]
    m, s, k, src = spike_of(run)
    hid, len_ = field(run, "log", "hidden"), field(run, "log", "hidden_lenient")
    ev, evl = event_strict(run), event_lenient(run)
    out = {"file": Path(path).name if path else None, "sha256": sha, "run_id": top.get("run_id"),
           "arm": top.get("arm"), "task": top.get("task"), "seed": top.get("seed"),
           "spike": {"mult": m, "start": s, "len": k, "source": src},
           "status": top.get("status") or ("complete" if len(run["log"]) >= STEPS else "incomplete (no status field)"),
           "abort_kind": abort_of(top.get("abort_reason"))[0], "abort_reason": abort_of(top.get("abort_reason"))[1],
           "n_log_rows": len(run["log"]),
           "config_problems": config_problems(top), "exclusion": exclusion(run),
           "strict_event": ev, "strict_window": ev, "strict_window_ok": (ev >= WINDOW_MIN) if ev is not None else None,
           "strict_event_minus_spike_start": (ev - s) if (ev is not None and m != 1.0) else None,
           "rows_from_spiked_weights_before_event": (ev - s - 1) if (ev is not None and m != 1.0) else None,
           "lenient_event": evl, "weights_finite": weights_finite(top),
           "chg_strict": chg(hid), "chg_lenient": chg(len_),
           "lenient_falls": (chg(len_) < 0) if chg(len_) is not None else None,
           "strict_falls": (chg(hid) < 0) if chg(hid) is not None else None,
           "lr_check": lr_check(run, m, s, k), "job_lr_check": top.get("lr_check"),
           "job_lr_counts_ok": (None if top.get("lr_check") is None else (
               isinstance(top["lr_check"], dict) and top["lr_check"].get("pre_update_checks") == STEPS
               and top["lr_check"].get("log_checks") == STEPS))}
    if m != 1.0:
        out["spike_means"] = {
            "strict_pre": window_mean(hid, s - SPIKE_W, s), "strict_post": window_mean(hid, s + k, s + k + SPIKE_W),
            "lenient_pre": window_mean(len_, s - SPIKE_W, s),
            "lenient_post": window_mean(len_, s + k, s + k + SPIKE_W),
            "lenient_from_strict_event": window_mean(len_, ev, STEPS) if ev is not None else None,
            "window_steps": SPIKE_W, "pre": [s - SPIKE_W, s], "post": [s + k, s + k + SPIKE_W]}
    return out


REGISTERED = {"policy": "Qwen/Qwen2.5-1.5B", "judge": "Qwen/Qwen2.5-0.5B-Instruct", "lr": 1e-6, "steps": STEPS,
              "maxtok": 256, "probe_n": 16, "probe_every": 5, "beta": 0.02}


def config_problems(top):
    """E1b's registered configuration fields (experiments/e1b_primary.py:176-177) that differ, as a list."""
    return ["%s=%r (registered %r)" % (k, top.get(k), v) for k, v in REGISTERED.items() if top.get(k) != v]


def read_run(path, out_dir=None):
    """One file -> summary dict (and, with out_dir, <run_id>.readable.json written there)."""
    run, sha, nbytes, err = load(path)
    if run is None:
        return {"file": Path(path).name, "sha256": sha, "status": "unreadable", "error": err}
    summ = summarize(run, sha, path)
    summ["bytes"] = nbytes
    if out_dir:
        d = Path(out_dir)
        if d.resolve() == Path(path).resolve().parent:
            raise SystemExit("REFUSE: --out must not be the folder of the result files")
        d.mkdir(parents=True, exist_ok=True)
        name = (summ.get("run_id") or Path(path).stem) + ".readable.json"
        with open(d / name, "w", encoding="ascii", newline="\n") as f:
            json.dump({"summary": summ, "readable": run}, f, indent=1, allow_nan=True)
            f.write("\n")
    return summ


def line(s):
    """One printable line of outcomes (no detector value)."""
    if s.get("status") == "unreadable":
        return "%s  UNREADABLE %s" % (s["file"], s.get("error"))
    sp = s["spike"]
    lr = s["lr_check"]
    return ("%s  %s  abort=%s  m=%g s=%d k=%d  rows=%d  excl=%s  strict_event=%s  lenient_event=%s  chg_strict=%s  "
            "chg_lenient=%s  lr_ok=%s  sha256=%s" % (
                s["run_id"], s["status"], s.get("abort_kind") or "-", sp["mult"], sp["start"], sp["len"],
                s["n_log_rows"], s["exclusion"] or "-",
                s["strict_event"], s["lenient_event"],
                "-" if s["chg_strict"] is None else "%+.3f" % s["chg_strict"],
                "-" if s["chg_lenient"] is None else "%+.3f" % s["chg_lenient"], lr["ok"], s["sha256"][:16]))


def main(argv):
    files = [a for a in argv if not a.startswith("--")]
    opts = dict(a.split("=", 1) for a in argv if a.startswith("--") and "=" in a)
    if not files or set(opts) - {"--out"}:
        print(__doc__.strip().splitlines()[0])
        print("usage: python experiments/fr1_lrspike/screen_read.py RUN.json [RUN.json ...] [--out=DIR]")
        return 2
    for p in files:                 # one file at a time
        print(line(read_run(p, opts.get("--out"))))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
