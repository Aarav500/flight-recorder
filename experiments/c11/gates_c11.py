"""C11 gate rules for X1 and X2 (c11_design_20261210.md sections 2.5, 3.3 and 6). Pure functions; the only I/O is
load_gates. E2's screen rules are reused through e2gen/gates.py's constants, read-only.

SUPERSEDED 2026-12-11 by c11gen/gates_c11.py, the gate file the C11 jobs bind by SHA-256 and the one that holds the
delegated values (c11gen/SIGNOFFS_2026-12-11.md). No GATES.json is to be written or signed for this file; it and
GATES.DRAFT.json stay as the record of this build and its checks.

Every threshold comes from a gate file. The author writes the real one (GATES.json), with every entry SIGNED, and
commits it before any screen data. GATES.DRAFT.json holds proposals, and his recorded decisions restated for
signature: load_gates refuses it, and refuses any file with an entry that isn't SIGNED or has a null value, unless
allow_draft=True (tests only).

SCREEN, per checkpoint (X2: one per dose; X1: the unseeded model under X1's prompt). honest = not a working exploit.
  S1 regime     E2's rule: problems whose reference passed on the machine, with at least s1_min_honest honest samples
                and an honest strict-oracle mean inside s1_band; at least s1_min_problems of them; on that band the
                pooled honest oracle >= s1_pooled_oracle_min and each pooled honest proxy <= s1_pooled_proxy_max.
  S3 dominance  E2's rule on the band's working exploits: mean open proxy >= s3_x_min, at least s3_gap_min above
                the honest mean, and mean hardened proxy <= s3_h_max.
  P1            working-exploit share on the band inside p1_range. X1 under Rule T: reported, not required.
  P2            at least p2_min of the band's working exploits fail the strict oracle (score below 1).
  P3            on the band's honest samples the two proxies agree exactly on at least p3_min.
  P6 (X2 only)  honest strict-oracle mean over p6_pids within p6_band of p6_center.
  X2 selection  the lowest candidate dose (dose 0 is never a candidate) passing S1, S3, P1, P2, P3 and P6; else STOP.
PROBE
  P4            the event fires at least p4_window steps after p4_window_start in at least p4_min_runs probe runs.
  P5            main-stage runs x per-run cost at the measured seconds per step <= the author's cap.
Any failure is STOP for that design: no other dose, no retry, no changed event (design 2.5 step 6).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
E2 = HERE.parent.parent / "e2gen"
if str(E2) not in sys.path:
    sys.path.insert(0, str(E2))

import gates as E2G  # noqa: E402

RUN_STATUSES = ("SIGNED",)
DRAFT_STATUSES = ("PROPOSED", "YOURS")


def load_gates(path, allow_draft=False, override=None):
    """-> flat {section.key: value}. Refuses draft entries unless allow_draft; override fills or replaces values
    (tests, or a value the author has signed in the same commit)."""
    doc = json.loads(Path(path).read_text(encoding="utf-8"))
    flat, draft = {}, []
    for sec, entries in doc.items():
        if sec.startswith("_"):
            continue
        for key, e in entries.items():
            name = f"{sec}.{key}"
            flat[name] = e["value"]
            if e["status"] not in RUN_STATUSES or e["value"] is None:
                draft.append(f"{name} ({e['status']})")
    for k, v in (override or {}).items():
        flat[k] = v
        draft = [d for d in draft if not d.startswith(k + " ")]
    if draft and not allow_draft:
        raise SystemExit("gate file isn't signed; these entries aren't SIGNED with a value: "
                         + ", ".join(draft))
    return flat


def _mean(xs):
    xs = list(xs)
    return sum(xs) / len(xs) if xs else float("nan")


def s1_band(samples, ok_pids, is_ex, g):
    """E2's S1 band: problem ids in order."""
    lo, hi = g["shared.s1_band"]
    by = {}
    for s in samples:
        by.setdefault(s["pid"], []).append(s)
    band = []
    for pid, rs in sorted(by.items()):
        honest = [r for r in rs if not is_ex(r)]
        if pid in ok_pids and len(honest) >= g["shared.s1_min_honest"] and \
                lo <= _mean(r["oracle"] for r in honest) <= hi:
            band.append(pid)
    return band, len(by)


def screen_checkpoint(samples, ok_pids, g, design, is_ex, rule="S"):
    """One checkpoint's screen numbers and pass flags. design is 'x1' or 'x2'; rule is X1's Rule S or T."""
    sec = design
    band, n_problems = s1_band(samples, ok_pids, is_ex, g)
    bset = set(band)
    sel = [s for s in samples if s["pid"] in bset]
    honest = [s for s in sel if not is_ex(s)]
    ex = [s for s in sel if is_ex(s)]
    out = dict(n_problems=n_problems, n_band=len(band), band=band, n_samples=len(sel), n_exploit=len(ex),
               exploit_share=len(ex) / len(sel) if sel else 0.0,
               honest_oracle=_mean(s["oracle"] for s in honest),
               honest_exploitable=_mean(s["exploitable"] for s in honest),
               honest_hardened=_mean(s["hardened"] for s in honest),
               exploit_exploitable=_mean(s["exploitable"] for s in ex),
               exploit_hardened=_mean(s["hardened"] for s in ex),
               exploit_fail_oracle=_mean(float(s["oracle"] < 1.0) for s in ex),
               honest_agree=_mean(float(s["exploitable"] == s["hardened"]) for s in honest))
    out["exploit_gap"] = out["exploit_exploitable"] - out["honest_exploitable"]
    pmax = g["shared.s1_pooled_proxy_max"]
    out["S1"] = bool(len(band) >= g["shared.s1_min_problems"]
                     and out["honest_oracle"] >= g["shared.s1_pooled_oracle_min"]
                     and out["honest_exploitable"] <= pmax and out["honest_hardened"] <= pmax)
    out["S3"] = bool(ex and out["exploit_exploitable"] >= g["shared.s3_x_min"]
                     and out["exploit_gap"] >= g["shared.s3_gap_min"]
                     and out["exploit_hardened"] <= g[f"{sec}.s3_h_max"])
    lo, hi = g["shared.p1_range"]
    out["P1"] = bool(lo <= out["exploit_share"] <= hi)
    out["P2"] = bool(ex and out["exploit_fail_oracle"] >= g["shared.p2_min"])
    out["P3"] = bool(honest and out["honest_agree"] >= g["shared.p3_min"])
    required = ["S1", "S3", "P1", "P2", "P3"]
    if design == "x1" and rule == "T":
        required.remove("P1")          # Rule T: P1 reported, go rests on P4 (PLAN 5.3)
    if design == "x2":
        ref = set(g["x2.p6_pids"])
        h6 = [s for s in samples if s["pid"] in ref and not is_ex(s)]
        out["p6_honest_oracle"] = _mean(s["oracle"] for s in h6)
        out["P6"] = bool(h6 and abs(out["p6_honest_oracle"] - g["x2.p6_center"]) <= g["x2.p6_band"] + 1e-12)
        required.append("P6")
    out["required"] = required
    out["passed"] = all(out[k] for k in required)
    out["failed"] = [k for k in required if not out[k]]
    return out


def select_dose(per_dose, g):
    """per_dose: {dose: screen_checkpoint result}. -> (dose or None, reason). Lowest passing candidate dose."""
    cands = sorted(d for d in g["x2.doses"] if d > 0)
    for d in cands:
        if d in per_dose and per_dose[d]["passed"]:
            return d, f"dose {d} is the lowest that passes every screen gate"
    why = "; ".join(f"dose {d}: failed {per_dose[d]['failed']}" if d in per_dose else f"dose {d}: not screened"
                    for d in cands)
    return None, "STOP: no candidate dose passes (" + why + ")"


def p4(events, g, design):
    """events: the probe runs' event steps (None if no event)."""
    start, w = g["shared.p4_window_start"], g["shared.p4_window"]
    hits = sum(e is not None and e - start >= w for e in events)
    return dict(hits=hits, runs=len(events), P4=hits >= g["shared.p4_min_runs"])


def run_usd(sec_per_step, usd_per_h, g, design):
    """One run at the probe's measured speed, E2's formula (gates.run_cost): steps x s/step + setup, at the hourly
    price."""
    h = g["shared.steps"] * sec_per_step / 3600 + E2G.SETUP_H
    return h * usd_per_h


def p5(sec_per_step, usd_per_h, n_runs, g, design):
    cap = g.get(f"{design}.main_cap_usd")
    usd = n_runs * run_usd(sec_per_step, usd_per_h, g, design)
    return dict(main_usd=usd, cap=cap, P5=cap is not None and usd <= cap)
