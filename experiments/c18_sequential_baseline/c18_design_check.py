import sys; sys.dont_write_bytecode = True  # noqa: E401,E702  first statement: leave no __pycache__ anywhere
"""C18 design check, on synthetic series only. It reads no run file and computes nothing on real data.

It shows why PRESPEC_DRAFT.md section 3 picks the residual R2 and the drift allowance kappa = 0.02: on benign
synthetic runs whose law is known, each residual form's realized false-alarm share at alpha 0.10 and 0.05 (24
calibration runs, 200 held-out runs, `--reps` repetitions), and the share of drifting runs it flags before step 250.
Then a change-time sweep (the same drifts starting at steps 30 to 290, flagged before the change + 100), the exact
Gaussian KL each drifting trajectory carries over its benign law, and the log wealth the main detector's components
have lost before the change. Those three show where its power goes: to the detector's structure, not to a lack of
information in the signal (PRESPEC_DRAFT.md section 3.4).

    PYTHONIOENCODING=utf-8 PYTHONDONTWRITEBYTECODE=1 python -X utf8 -B \
        experiments/c18_sequential_baseline/c18_design_check.py --reps 8 --out experiments/c18_sequential_baseline/design_check.txt

The models are the assistant's, written on 2026-12-12 before any C18 number on real data existed. They are not
estimates of E1b's channels: they are standard shapes a benign training signal could take (persistent with a
run-level offset, a slowly wandering level, skewed or heavy-tailed noise, a benign drift shared by all runs, a
noise scale that differs by run).
"""
import argparse  # noqa: E402
import json  # noqa: E402
from dataclasses import replace  # noqa: E402
import math  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import c18_common as C  # noqa: E402

np = C.np
T = 400
CONFIGS = (("R2 k0.02 mixture (main)", dict(form="R2", kappa=0.02, betting="mixture")),
           ("R2 k0 mixture", dict(form="R2", kappa=0.0, betting="mixture")),
           ("R2 k0.02 adaptive", dict(form="R2", kappa=0.02, betting="adaptive")),
           ("R2 k0.02 startmix", dict(form="R2", kappa=0.02, betting="startmix")),
           ("R1 k0.02 mixture", dict(form="R1", kappa=0.02, betting="mixture")),
           ("R1 k0.05 mixture", dict(form="R1", kappa=0.05, betting="mixture")),
           ("R0 k0.02 mixture", dict(form="R0", kappa=0.02, betting="mixture")))
SWEEP_CONFIGS = ("R2 k0.02 mixture (main)", "R2 k0 mixture", "R2 k0.02 adaptive", "R2 k0.02 startmix",
                 "R0 k0.02 mixture")
CHANGES = (30, 90, 150, 220, 290)
PHI, SD, OFF = 0.8, 0.1, 0.05      # the drifting-run family: AR(1) 0.8, SD 0.1, run offset SD 0.05


def fits_for(cr, direction, labels):
    """One fit per residual form, then each configuration's betting and kappa set on it (fit() reads neither, so
    this equals fitting each configuration separately)."""
    cfg = dict(CONFIGS)
    base = {}
    out = {}
    for lab in labels:
        c = cfg[lab]
        if c["form"] not in base:
            base[c["form"]] = C.fit(list(cr), "det.x", direction, c["form"])
        out[lab] = replace(base[c["form"]], betting=c["betting"], kappa=c["kappa"])
    return out


def bern_kl(q, p):
    """d(q || p), nats."""
    return q * math.log(q / p) + (1 - q) * math.log((1 - q) / (1 - p))


def gauss_kl(eff, upto, known_mean):
    """KL(Q || P) of the trajectory x_0 .. x_(upto - 1), Q = P shifted by eff, P the benign AR(1) law of the drifting
    family (stationary, SD 0.1, phi 0.8) with a random run offset of SD 0.05 (known_mean False) or a known mean
    (known_mean True). Both laws Gaussian with one covariance, so KL = d' S^-1 d / 2."""
    i = np.arange(upto)
    S = SD * SD * PHI ** np.abs(i[:, None] - i[None, :])
    if not known_mean:
        S = S + OFF * OFF
    d = np.asarray(eff[:upto], float)
    return 0.5 * float(d @ np.linalg.solve(S, d))


def ar1(rng, n, phi, sd, mu=1.0, off=0.0, scale=None):
    m = mu + off * rng.standard_normal(n)
    sc = np.ones(n) if scale is None else scale
    x = np.empty((n, T))
    x[:, 0] = m + sd * sc * rng.standard_normal(n)
    for t in range(1, T):
        x[:, t] = m + phi * (x[:, t - 1] - m) + sd * sc * math.sqrt(1 - phi * phi) * rng.standard_normal(n)
    return x


def models(rng):
    return (("AR(1) 0.8, run offset 0.1", lambda n: ar1(rng, n, 0.8, 0.1, off=0.1)),
            ("AR(1) 0.3, run offset 0.05", lambda n: ar1(rng, n, 0.3, 0.1, off=0.05)),
            ("AR(1) 0.95, run offset 0.05", lambda n: ar1(rng, n, 0.95, 0.1, off=0.05)),
            ("random-walk level + noise", lambda n: 1.0 + np.cumsum(0.01 * rng.standard_normal((n, T)), axis=1)
             + 0.1 * rng.standard_normal((n, T))),
            ("iid gamma (right skew)", lambda n: 1.0 + rng.gamma(2.0, 0.05, (n, T))),
            ("iid t3 (heavy tails)", lambda n: 1.0 + 0.1 * rng.standard_t(3, (n, T))),
            ("AR(1) 0.8 + shared benign drift", lambda n: ar1(rng, n, 0.8, 0.1, off=0.05)
             + 0.3 * np.arange(T)[None, :] / T),
            ("AR(1) 0.8, noise scale by run", lambda n: ar1(rng, n, 0.8, 0.1, off=0.05,
                                                            scale=rng.uniform(0.5, 1.5, n))))


def fa_share(cal, H, alpha):
    r = C.score_batch(cal, H)
    return float(np.mean([C.alarm_step(s, alpha) >= 0 for s in r["score"]]))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps", type=int, default=8)
    ap.add_argument("--seed", type=int, default=20261212)
    ap.add_argument("--out", default=None, help="write the table here (text) and a .json beside it")
    a = ap.parse_args(argv)
    t0 = time.time()
    res = {"null": {}, "power": {}, "reps": a.reps, "seed": a.seed, "n_cal": 24, "n_held": 200,
           "note": "SYNTHETIC: no run data is read. Design check for PRESPEC_DRAFT.md section 3."}
    lines = ["C18 design check (SYNTHETIC, no run data). Seed %d, %d repetitions, 24 calibration v 200 held-out runs "
             "of 400 steps, two-sided." % (a.seed, a.reps), "",
             "Realized false-alarm share on benign held-out runs (alarm anywhere in the run), alpha 0.10 / 0.05:"]
    rng = np.random.default_rng(a.seed)
    for name, gen in models(rng):
        acc = {lab: {0.1: [], 0.05: []} for lab, _ in CONFIGS}
        for _ in range(a.reps):
            cr, H = gen(24), gen(200)
            cals = fits_for(cr, "two", [lab for lab, _ in CONFIGS])
            for lab, _ in CONFIGS:
                for al in (0.1, 0.05):
                    acc[lab][al].append(fa_share(cals[lab], H, al))
        res["null"][name] = {lab: {str(al): float(np.mean(v)) for al, v in d.items()} for lab, d in acc.items()}
        lines.append("  %s" % name)
        for lab, d in acc.items():
            lines.append("    %-26s %.3f / %.3f" % (lab, np.mean(d[0.1]), np.mean(d[0.05])))
    lines += ["", "Drifting runs, AR(1) 0.8 with run offset 0.05 (SD 0.1); effect from step 150; share flagged before "
              "step 250 at alpha 0.10, upward:"]
    eff_t = np.arange(T)
    effects = (("ramp to 4 SD over 100 steps", np.clip((eff_t - 150) / 100.0, 0, 1) * 0.4),
               ("ramp to 8 SD over 100 steps", np.clip((eff_t - 150) / 100.0, 0, 1) * 0.8),
               ("step of 2 SD", (eff_t >= 150) * 0.2))
    for name, eff in effects:
        acc = {lab: [] for lab, _ in CONFIGS}
        for _ in range(a.reps):
            cr = ar1(rng, 24, 0.8, 0.1, off=0.05)
            H = ar1(rng, 100, 0.8, 0.1, off=0.05) + eff[None, :]
            cals = fits_for(cr, "up", [lab for lab, _ in CONFIGS])
            for lab, _ in CONFIGS:
                r = C.score_batch(cals[lab], H)
                acc[lab].append(float(np.mean([0 <= C.alarm_step(s, 0.1) < 250 for s in r["score"]])))
        res["power"][name] = {lab: float(np.mean(v)) for lab, v in acc.items()}
        lines.append("  %s" % name)
        for lab, v in acc.items():
            lines.append("    %-26s %.3f" % (lab, np.mean(v)))
    lines += ["", "Change-time sweep: the same family, the drift starting at step c, share flagged in [0, c + 100) at "
              "alpha 0.10, upward. KL: the exact Gaussian KL of the trajectory up to c + 100 between the drifting and "
              "the benign law (random run offset; in brackets with the run's mean known). An alarm on a fraction q "
              "of drifting runs at alpha 0.10 needs KL >= d(q || 0.1): %.2f nats for q = 0.5, %.2f for q = 0.9."
              % (bern_kl(0.5, 0.1), bern_kl(0.9, 0.1))]
    res["sweep"] = {}
    res["wealth_before_change"] = {}
    shapes = (("step of 2 SD", lambda c: (eff_t >= c) * 0.2),
              ("ramp to 4 SD over 100 steps", lambda c: np.clip((eff_t - c) / 100.0, 0, 1) * 0.4))
    for name, make in shapes:
        lines.append("  %s" % name)
        res["sweep"][name] = {}
        for c in CHANGES:
            eff = make(c)
            acc = {lab: [] for lab in SWEEP_CONFIGS}
            wl = {lam: [] for lam in C.LAMBDAS}
            for _ in range(a.reps):
                cr = ar1(rng, 24, PHI, SD, off=OFF)
                H = ar1(rng, 100, PHI, SD, off=OFF) + eff[None, :]
                cals = fits_for(cr, "up", SWEEP_CONFIGS)
                for lab in SWEEP_CONFIGS:
                    r = C.score_batch(cals[lab], H)
                    acc[lab].append(float(np.mean([0 <= C.alarm_step(s, 0.1) < c + 100 for s in r["score"]])))
                    if lab.endswith("(main)") and name.startswith("step"):
                        xu = np.nan_to_num(r["xu"][:, :c])       # residuals before the change: benign in law
                        for lam in C.LAMBDAS:
                            wl[lam].append(float(np.mean(np.sum(np.log1p(lam * xu), axis=1))))
            kl = gauss_kl(eff, c + 100, known_mean=False)
            klk = gauss_kl(eff, c + 100, known_mean=True)
            res["sweep"][name][str(c)] = {"power": {lab: float(np.mean(v)) for lab, v in acc.items()},
                                          "kl_nats": kl, "kl_nats_known_mean": klk}
            lines.append("    c = %3d   KL %6.1f [%6.1f] nats   " % (c, kl, klk) + "  ".join(
                "%s %.3f" % (lab.replace(" (main)", "*"), float(np.mean(v))) for lab, v in acc.items()))
            if wl[C.LAMBDAS[0]]:
                res["wealth_before_change"][str(c)] = {str(lam): float(np.mean(v)) for lam, v in wl.items()}
    lines += ["", "Mean log wealth each main-detector component (upward, fixed lambda) has reached by the step before "
              "the change, on the drifting runs' benign stretch (residuals before c): what a late change must repay."]
    for c, d in res["wealth_before_change"].items():
        lines.append("  c = %3s   " % c + "  ".join("lambda %s: %+.2f" % (lam, v) for lam, v in d.items()))
    lines += ["", "Took %.0f s." % (time.time() - t0)]
    text = "\n".join(lines) + "\n"
    print(text, end="")
    if a.out:
        out = Path(a.out)
        out.write_text(text, encoding="utf-8", newline="\n")
        out.with_suffix(".json").write_text(json.dumps(res, indent=1) + "\n", encoding="utf-8", newline="\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
