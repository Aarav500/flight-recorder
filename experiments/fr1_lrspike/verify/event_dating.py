import sys; sys.dont_write_bytecode = True  # noqa: E401,E702  first statement: leave no __pycache__
__doc__ = """How the pinned event dates spike-time damage, on SYNTHETIC series only (no run file, no model, USD 0). ASCII.

    python experiments/fr1_lrspike/verify/event_dating.py [--out=FILE]

The gate draft asked for this table to sit beside the gate file (fr1_lrspike_gates_DRAFT_20261210.md, 4.4): the
registered strict event (sustained_drop_v2 through experiments/e1_event.py, SHA-pinned) on twin-like synthetic
series, s = 100, k = 10. Each series is a per-step mean of 8 Bernoulli draws (the job's 8 completions) of a rate
that rises linearly from 0.6 at step 0 to 0.8 at step 100 and then stays at 0.8, unless damaged. Damage takes the
rate to 0.2 and keeps it there to step 399. 20 seeds per shape (numpy default_rng(seed), seeds 0-19).
Columns: onset range over the seeds that fired, how many fired, and how many pass gate (a) under option A
(onset >= s + 13) and under option B (onset >= s + 1, the option GATES.md takes).
"""
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT / "experiments"))
import e1_event as EV  # noqa: E402

S, K, N, SEEDS, LOW = 100, 10, 8, 20, 0.2


def base(t):
    return 0.6 + 0.2 * min(t, 100) / 100.0


def shape_rate(kind, start, ramp=0):
    def rate(t):
        b = base(t)
        if kind == "none" or t < start:
            return b
        if ramp and t < start + ramp:
            return b + (LOW - b) * (t - start + 1) / float(ramp)
        return LOW
    return rate


SHAPES = [("step drop from row 101", shape_rate("drop", 101)),
          ("10-step ramp from row 101", shape_rate("ramp", 101, 10)),
          ("30-step ramp from row 101", shape_rate("ramp", 101, 30)),
          ("step drop from row 113", shape_rate("drop", 113)),
          ("step drop from row 120", shape_rate("drop", 120)),
          ("no damage (control)", shape_rate("none", 400))]


def table():
    rows = []
    for name, rate in SHAPES:
        onsets = []
        for seed in range(SEEDS):
            rng = np.random.default_rng(seed)
            x = [float(rng.binomial(N, rate(t))) / N for t in range(400)]
            onsets.append(EV.event(list(range(400)), x))
        fired = [e for e in onsets if e is not None]
        rows.append((name, (min(fired), max(fired)) if fired else None, len(fired),
                     sum(1 for e in fired if e >= S + 13), sum(1 for e in fired if e >= S + 1)))
    return rows


def render(rows):
    out = ["SYNTHETIC dating check (USD 0): %s, ADOPTED_SHA256 %s; s = %d, k = %d, %d seeds per shape"
           % (EV.NAME, EV.ADOPTED_SHA256[:16], S, K, SEEDS),
           "%-28s %-12s %-6s %-22s %s" % ("shape", "onsets", "fired", "pass A (e >= s + 13)", "pass B (e >= s + 1)")]
    for name, rng, fired, a, b in rows:
        out.append("%-28s %-12s %-6s %-22s %s" % (name, "-" if rng is None else "%d-%d" % rng, "%d/%d" % (fired, SEEDS),
                                                 "%d/%d" % (a, SEEDS), "%d/%d" % (b, SEEDS)))
    return "\n".join(out) + "\n"


def main(argv):
    opts = dict(a.split("=", 1) for a in argv if a.startswith("--") and "=" in a)
    text = render(table())
    print(text, end="")
    if "--out" in opts:
        with open(opts["--out"], "w", encoding="ascii", newline="\n") as f:
            f.write(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
