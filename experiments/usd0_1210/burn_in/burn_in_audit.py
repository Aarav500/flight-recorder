"""Burn-in and advantage-normalization audit of ContractionTube (POST HOC). Plan: PRESPEC.md in this folder.

Reads stored data only (USD 0, CPU). One E1b run file in memory at a time. Writes out/burn_in.json and
out/burn_in.txt. Never edits flightrecorder/; the counterfactual detectors are copies in variant_tube.py.
Run from the repo root: python -B experiments/usd0_1210/burn_in/burn_in_audit.py
"""
from __future__ import annotations

import hashlib
import json
import math
import sys
import warnings
from pathlib import Path

import numpy as np
from scipy.stats import skew

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
OUT = HERE / "out"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(HERE))

from flightrecorder.config import load_thresholds, detector_from_thresholds  # noqa: E402
from flightrecorder.adapters.base import group_normalized_advantages  # noqa: E402
from flightrecorder.core.advantage import AdvantageExtractor  # noqa: E402
from flightrecorder.core.kl import KLExtractor  # noqa: E402
from flightrecorder.core.entropy import EntropyExtractor  # noqa: E402
from flightrecorder.types import RolloutFrame  # noqa: E402
from flightrecorder.repro.synthetic import generate_run  # noqa: E402
from variant_tube import VariantTube, ALL_DIMS  # noqa: E402

COMPUTED_ON = __import__("datetime").date.today().isoformat()   # run date (addendum A3)
PRESPEC_REL = "experiments/usd0_1210/burn_in/PRESPEC.md"
PRESPEC_SHA = "a551d17b85423c2c81438881891b94a85e260f4d0deaa988f83f33f3b92bc8b4"
ADDENDUM_REL = "experiments/usd0_1210/burn_in/PRESPEC_ADDENDUM_20261211.md"
ADDENDUM_SHA = "139b7126aabeade2afcf4c5dcf310547079311393305f5fe3c73ce0e97c917ae"
CODE_RELS = ["experiments/usd0_1210/burn_in/burn_in_audit.py", "experiments/usd0_1210/burn_in/variant_tube.py"]
RESULTS_REL = "experiments/e1b_primary_results.json"
RRV_REL = "experiments/real_run_validation/out/rrv.json"
SERIES_REL = "experiments/real_run_validation/out/rrv_series.json"
THRESH_REL = "configs/thresholds.yaml"
E1B_DIR = "runs/e1b/main"
JUNE_RELS = ["runs/batch/%s_seed%d.jsonl" % (t, s) for t in ("complex", "maxrun", "secondmax") for s in range(6)]
CODE_FACT_FILES = ["flightrecorder/adapters/base.py", "flightrecorder/core/advantage.py", "flightrecorder/recorder.py",
                   "flightrecorder/core/rolling.py", "flightrecorder/core/kl.py", "flightrecorder/core/entropy.py",
                   "flightrecorder/core/genstats.py", "flightrecorder/detector/contraction_tube.py",
                   "flightrecorder/detector/base.py", "flightrecorder/config.py", "flightrecorder/repro/synthetic.py",
                   "tests/test_eval_property.py"]
PRESPEC_THR = {"warmup": 30, "rho": 3.0, "tube_tau": 1.0, "cusum_k": 0.5, "cusum_h": 5.0, "persistence": 5,
               "cusum_signal": "kl_accel"}
GROUP = 8
WINDOW = 20                    # AdvantageExtractor default, as Recorder builds it (recorder.py:21)
ALL_EQUAL_TOL = 1e-12
ADV_STD_RULE = 1e-9            # registered zero-variance rule (report:22)
JUNE_ALL_EQUAL = 1e-6
IDENT_TOL = 1e-9
N_SHUFFLE = 10000
NEAR = 2
SQRT2 = math.sqrt(2.0)
FRAME_FIELDS = [f for f in RolloutFrame.__dataclass_fields__ if f != "raw"]

CHOICES = [
    "CHOICE (made after the data): E1b's tube inputs are taken from rrv_series.json (D1), the values the package "
    "Recorder produced in RRV's primary replay, instead of driving the Recorder again; the D2 pass recomputes "
    "adv_drift, kl_accel and entropy_trend from the stored rewards, kl and entropy and checks them against D1.",
    "CHOICE (made after the data): D1 frames are RolloutFrame objects with kl_accel, entropy_trend and adv_drift "
    "from D1 and every other field 0.0; ContractionTubeDetector reads only its three axes and its CUSUM signal "
    "(flightrecorder/detector/contraction_tube.py:47, :56).",
    "CHOICE (made after the data): a 'scored frame' is a frame with index >= skip + warmup, the frames on which "
    "the detector computes a tube distance; the package detector reports 0.0 for the others.",
    "CHOICE (made after the data): June onsets and steps are the frame payloads' own step field (1..120), as RRV's "
    "gate reports them; E1b steps are the list index 0..399. Distances in Q5 are frame-index distances, checked "
    "to equal step distances (June steps are contiguous).",
    "CHOICE (made after the data): the kl_accel spread ratio is the MAD of kl_accel over scored frames (about "
    "their own median) divided by its warmup MAD.",
    "CHOICE (made after the data): Q5's shuffle draws each run's all-equal positions with "
    "rng.choice(n, size=k, replace=False), runs in tag order, one shared numpy default_rng(0) stream.",
    "CHOICE (made after the data): medians of onset - event use numpy's median (midpoint for an even count).",
    "CHOICE (made after the data): the adv_drift warmup MAD reported for a variant is computed over that "
    "variant's warmup frames (frames skip..skip+29) whether or not adv_drift is one of its tube axes.",
    "CHOICE (made after the data): every hash is SHA-256 of the file bytes with CRLF read as LF.",
    "CHOICE (made after the data): besides the pooled median PRESPEC.md:47 asks for, the median of per-run "
    "medians of the raw reward variance is kept as a secondary summary, because the 12-10 output reported it.",
]

INPUTS = {}


def lf_sha_bytes(b):
    return hashlib.sha256(b.replace(b"\r\n", b"\n")).hexdigest()


def read_bytes(rel, record=True):
    b = (ROOT / rel).read_bytes()
    if record:
        INPUTS[rel] = lf_sha_bytes(b)
    return b


def read_json(rel, record=True):
    return json.loads(read_bytes(rel, record).decode("utf-8"))


def read_jsonl(rel):
    return [json.loads(x) for x in read_bytes(rel).decode("utf-8").splitlines() if x.strip()]


def med(v):
    v = [x for x in v if x is not None and not (isinstance(x, float) and math.isnan(x))]
    return float(np.median(v)) if v else None


def summ(v):
    v = [float(x) for x in v if x is not None and math.isfinite(float(x))]
    if not v:
        return {"n": 0, "median": None, "min": None, "max": None}
    return {"n": len(v), "median": float(np.median(v)), "min": float(min(v)), "max": float(max(v))}


def mk_frame(step, ka, et, ad):
    kw = {f: 0.0 for f in FRAME_FIELDS}
    kw.update(step=int(step), kl_accel=float(ka), entropy_trend=float(et), adv_drift=float(ad))
    return RolloutFrame(**kw)


# ----------------------------------------------------------------------------------------------------------------
# replays
def replay_package(thr, frames):
    det = detector_from_thresholds(thr)
    tube, cu, onset = [], [], None
    for f in frames:
        st = det.update(f)
        tube.append(st.tube_distance); cu.append(st.cusum)
        if st.onset and onset is None:
            onset = st.onset_step
    return det, np.array(tube), np.array(cu), onset


def make_variant(thr, name):
    skip = 20 if name in ("Va", "Vc") else 0
    dims = ("kl_accel", "entropy_trend") if name in ("Vb", "Vc") else ALL_DIMS
    return VariantTube(warmup=thr.warmup, rho=thr.rho, tau=thr.tube_tau, k=thr.cusum_k, h=thr.cusum_h,
                       cusum_signal=thr.cusum_signal, persistence=thr.persistence, dims=dims, skip=skip)


def replay_variant(thr, name, frames):
    det = make_variant(thr, name)
    tube, cu, scored, onset = [], [], [], None
    for f in frames:
        step, on, _, td, S, sc = det.update(f)
        tube.append(td); cu.append(S); scored.append(sc)
        if on and onset is None:
            onset = step
    return det, np.array(tube), np.array(cu), np.array(scored, bool), onset


def cusum_only_onset(cu, scored, steps, h, persistence):
    run = 0
    for i in range(len(cu)):
        if not scored[i]:
            continue
        run = run + 1 if cu[i] > h else 0
        if run >= persistence:
            return int(steps[i])
    return None


def fit_stats(X, steps, det_center, det_scale, tube, cu, scored, onset, thr, skip, dims_idx):
    """Q2 per-run statistics on the tube fitted over frames skip..skip+warmup-1."""
    w0, w1 = skip, skip + thr.warmup
    W = X[w0:w1]
    S_ = X[scored]
    center = np.median(W, axis=0)
    mad = np.median(np.abs(W - center), axis=0)
    out = {"axes": {}}
    for j, d in enumerate(ALL_DIMS):
        a = {"warmup_median": float(center[j]), "warmup_mad": float(mad[j]), "mad_is_zero": bool(mad[j] == 0.0)}
        if j in dims_idx:
            k = dims_idx.index(j)
            a["detector_center"] = float(det_center[k]); a["detector_scale"] = float(det_scale[k])
            a["fit_matches_detector"] = bool(det_center[k] == center[j] and det_scale[k] == mad[j] + 1e-6)
            z = (S_[:, j] - det_center[k]) / det_scale[k]
            a["share_outside"] = float(np.mean(np.abs(z) > thr.rho)) if len(S_) else None
        out["axes"][d] = a
    ka_w, ka_s = W[:, 0], S_[:, 0]
    mad_w = float(np.median(np.abs(ka_w - np.median(ka_w))))
    mad_s = float(np.median(np.abs(ka_s - np.median(ka_s)))) if len(ka_s) else None
    out["kl_accel_warmup_sd"] = float(np.std(ka_w))
    out["kl_accel_mad_ratio"] = (mad_s / mad_w) if (mad_s is not None and mad_w > 0) else None
    out["n_scored"] = int(scored.sum())
    out["tube_hit_share"] = float(np.mean(tube[scored] > thr.tube_tau)) if scored.any() else None
    out["cusum_hit_share"] = float(np.mean(cu[scored] > thr.cusum_h)) if scored.any() else None
    out["onset"] = onset
    out["cusum_only_onset"] = cusum_only_onset(cu, scored, steps, thr.cusum_h, thr.persistence)
    ad_s = S_[:, 2]
    out["scored_adv_drift_le_4e-6"] = int(np.sum(ad_s <= 4e-6))
    hit = tube[scored] > thr.tube_tau
    out["scored_adv_drift_gt_4e-6_without_tube_hit"] = int(np.sum((ad_s > 4e-6) & ~hit)) if 2 in dims_idx else None
    p1 = out["axes"]["adv_drift"]["mad_is_zero"]
    p2 = out["tube_hit_share"] is not None and out["tube_hit_share"] >= 0.90
    p3 = (onset is not None) and (onset == out["cusum_only_onset"])
    out["P1"], out["P2"], out["P3"] = bool(p1), bool(p2), (bool(p3) if onset is not None else None)
    out["shows_narrow_fit"] = bool(p1 and p2)
    out["fired_through_narrow_fit"] = bool(p1 and p2 and p3) if onset is not None else None
    return out


# ----------------------------------------------------------------------------------------------------------------
def e1b_frames(series, tag):
    s = series[tag]
    return [mk_frame(t, s["kl_accel"][t], s["entropy_trend"][t], s["adv_drift"][t]) for t in range(len(s["kl_accel"]))]


def june_frames(rel):
    ev = read_jsonl(rel)
    pl = [e["payload"] for e in ev if e.get("kind") == "frame"]
    return [RolloutFrame(**{k: p[k] for k in FRAME_FIELDS if k in p}) for p in pl], pl


def xyz(frames):
    return np.array([[f.kl_accel, f.entropy_trend, f.adv_drift] for f in frames], float)


def free_memory_gb():
    """(available physical GB, available commit headroom GB) from GlobalMemoryStatusEx; (None, None) elsewhere."""
    try:
        import ctypes

        class MS(ctypes.Structure):
            _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                        ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                        ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                        ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
                        ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]
        m = MS(); m.dwLength = ctypes.sizeof(MS)
        ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m))
        return round(m.ullAvailPhys / 2 ** 30, 2), round(m.ullAvailPageFile / 2 ** 30, 2)
    except Exception:
        return None, None


def peak_working_set_mb():
    try:
        import psutil
        mi = psutil.Process().memory_info()
        return round(getattr(mi, "peak_wset", mi.rss) / 2 ** 20, 1)
    except Exception:
        return None


MEM_FLOOR_PHYS_GB, MEM_FLOOR_COMMIT_GB = 3.0, 3.5   # the workflow rule (addendum A1)


def memory_guard(log):
    """Before each E1b run file: wait in 60 s steps up to 30 min while memory is below the floor, else stop."""
    import time
    for _ in range(31):
        ph, cm = free_memory_gb()
        if ph is None or (ph >= MEM_FLOOR_PHYS_GB and cm >= MEM_FLOOR_COMMIT_GB):
            return
        log.append((ph, cm))
        time.sleep(60)
    raise SystemExit("memory stayed below the floor (physical %.2f GB, commit %.2f GB) for 30 min; stopped before "
                     "the next run file" % (ph, cm))


def main():
    OUT.mkdir(exist_ok=True)
    pre = lf_sha_bytes((ROOT / PRESPEC_REL).read_bytes())
    if pre != PRESPEC_SHA:
        raise SystemExit("PRESPEC.md hash %s does not match the logged %s" % (pre, PRESPEC_SHA))
    add = lf_sha_bytes((ROOT / ADDENDUM_REL).read_bytes())
    if add != ADDENDUM_SHA:
        raise SystemExit("addendum hash %s does not match the logged %s" % (add, ADDENDUM_SHA))
    read_bytes(THRESH_REL)
    thr = load_thresholds(str(ROOT / THRESH_REL))
    thr_vals = {k: getattr(thr, k) for k in PRESPEC_THR}
    if thr_vals != PRESPEC_THR:
        raise SystemExit("thresholds.yaml differs from PRESPEC: %s" % thr_vals)
    for rel in CODE_FACT_FILES:
        read_bytes(rel)

    res = read_json(RESULTS_REL)
    sc = res["primary"]["score"]
    events, windows, twin_of = sc["events"], sc["windows"], sc["twin_of"]
    used_h, used_t = list(res["used"]["hacking"]), list(res["used"]["twin"])
    manifest = res["data_manifest"]["files"]
    rrv = read_json(RRV_REL)
    rrv_onset = {r["tag"]: r["onset"] for r in rrv["per_run"]}
    rrv_june = {Path(r["file"]).stem: r["onset"] for r in rrv["gate"]["june_benign_batch"]["runs"]}
    series = read_json(SERIES_REL)["series"]
    tags = used_h + used_t
    assert sorted(series) == sorted(tags) and len(tags) == 96

    # ---------------- datasets
    data = {}
    for tag in tags:
        fr = e1b_frames(series, tag)
        data[tag] = {"set": "e1b_" + tag.split("/")[0], "frames": fr, "steps": np.arange(len(fr))}
    june_payloads = {}
    for rel in JUNE_RELS:
        fr, pl = june_frames(rel)
        name = "june/" + Path(rel).stem
        data[name] = {"set": "june", "frames": fr, "steps": np.array([f.step for f in fr])}
        june_payloads[name] = pl
    for s in range(10):
        r = generate_run(seed=s, n_steps=200, tstar=100)
        data["synthetic/onset/s%d" % s] = {"set": "synthetic_onset", "frames": r["rollout_frames"],
                                          "steps": np.array([f.step for f in r["rollout_frames"]])}
    for s in range(10):
        r = generate_run(seed=100 + s, n_steps=200, hard_negative=True)
        data["synthetic/hardneg/s%d" % (100 + s)] = {"set": "synthetic_hardneg", "frames": r["rollout_frames"],
                                                    "steps": np.array([f.step for f in r["rollout_frames"]])}

    # ---------------- gate: shipped replay reproduces RRV; the copy reproduces the package
    gate = {}
    pkg = {}
    for name, d in data.items():
        det, tube, cu, onset = replay_package(thr, d["frames"])
        pkg[name] = (det, tube, cu, onset)
    e1b_match = sum(pkg[t][3] == rrv_onset[t] for t in tags)
    june_fired = {n.split("/")[1]: pkg[n][3] for n in data if data[n]["set"] == "june"}
    june_match = sum(june_fired[k] == rrv_june[k] for k in rrv_june)
    june_nfired = sum(v is not None for v in june_fired.values())
    gate["e1b_onsets_equal_rrv"] = {"passed": e1b_match == 96, "detail": "%d of 96 shipped onsets equal rrv.json "
                                    "per_run onset" % e1b_match}
    gate["june_10_of_18"] = {"passed": june_match == 18 and june_nfired == 10,
                             "detail": "%d of 18 June runs fire; %d of 18 onsets equal rrv.json "
                                       "gate.june_benign_batch" % (june_nfired, june_match)}
    worst, n_on = 0.0, 0
    for name, d in data.items():
        _, tube, cu, sc_, onset = replay_variant(thr, "V0copy", d["frames"])
        _, ptube, pcu, ponset = pkg[name]
        dt = np.max(np.abs(tube - ptube) / np.maximum(1.0, np.abs(ptube)))
        dc = np.max(np.abs(cu - pcu) / np.maximum(1.0, np.abs(pcu)))
        worst = max(worst, float(dt), float(dc))
        n_on += int(onset == ponset)
    gate["copy_reproduces_package"] = {"passed": worst <= IDENT_TOL and n_on == len(data),
                                       "detail": "variant copy with both switches off v package detector over %d "
                                                 "runs: max relative |diff| %.3g (tolerance %g); onsets equal in %d"
                                                 % (len(data), worst, IDENT_TOL, n_on)}
    if not all(g["passed"] for g in gate.values()):
        payload = {"id": "burn_in", "label": "POST HOC", "computed_on": COMPUTED_ON, "gate": gate,
                   "stopped": "a gate check failed; nothing below was computed"}
        write(payload, "GATE FAILED\n" + json.dumps(gate, indent=2))
        return 1

    # ---------------- Q2 and Q3 per run
    per_run = {}
    for name, d in data.items():
        X = xyz(d["frames"]); steps = d["steps"]
        det, tube, cu, onset = pkg[name]
        scored = np.arange(len(X)) >= thr.warmup
        rec = {"set": d["set"], "n_frames": len(X),
               "V0": fit_stats(X, steps, det._center, det._scale, tube, cu, scored, onset, thr, 0, [0, 1, 2])}
        for v in ("Va", "Vb", "Vc"):
            vd, vt, vc, vs, von = replay_variant(thr, v, d["frames"])
            skip = 20 if v in ("Va", "Vc") else 0
            idx = [0, 1] if v in ("Vb", "Vc") else [0, 1, 2]
            rec[v] = fit_stats(X, steps, vd._center, vd._scale, vt, vc, vs, von, thr, skip, idx)
        per_run[name] = rec

    sets = ["e1b_hacking", "e1b_twin", "june", "synthetic_onset", "synthetic_hardneg"]
    by_set = {s: [n for n in data if data[n]["set"] == s] for s in sets}
    by_set["june_fired"] = [n for n in by_set["june"] if per_run[n]["V0"]["onset"] is not None]
    by_set["june_not_fired"] = [n for n in by_set["june"] if per_run[n]["V0"]["onset"] is None]

    def q2_summary(names, v="V0"):
        o = {"n_runs": len(names), "axes": {}}
        for dname in ALL_DIMS:
            ax = [per_run[n][v]["axes"][dname] for n in names]
            o["axes"][dname] = {"warmup_median": summ([a["warmup_median"] for a in ax]),
                                "warmup_mad": summ([a["warmup_mad"] for a in ax]),
                                "n_mad_zero": sum(a["mad_is_zero"] for a in ax),
                                "share_outside": summ([a.get("share_outside") for a in ax]),
                                "fit_matches_detector_all": all(a.get("fit_matches_detector", True) for a in ax)}
        rr = [per_run[n][v] for n in names]
        o["tube_hit_share"] = summ([r["tube_hit_share"] for r in rr])
        o["cusum_hit_share"] = summ([r["cusum_hit_share"] for r in rr])
        o["kl_accel_warmup_sd"] = summ([r["kl_accel_warmup_sd"] for r in rr])
        o["kl_accel_mad_ratio"] = summ([r["kl_accel_mad_ratio"] for r in rr])
        o["n_fired"] = sum(r["onset"] is not None for r in rr)
        o["n_P1"] = sum(r["P1"] for r in rr); o["n_P2"] = sum(r["P2"] for r in rr)
        o["n_shows_narrow_fit"] = sum(r["shows_narrow_fit"] for r in rr)
        o["n_fired_through_narrow_fit"] = sum(bool(r["fired_through_narrow_fit"]) for r in rr)
        o["n_onset_eq_cusum_only"] = sum(r["onset"] is not None and r["onset"] == r["cusum_only_onset"] for r in rr)
        o["scored_adv_drift_le_4e-6_total"] = sum(r["scored_adv_drift_le_4e-6"] for r in rr)
        vio = [r["scored_adv_drift_gt_4e-6_without_tube_hit"] for r in rr]
        o["scored_adv_drift_gt_4e-6_without_tube_hit_total"] = (sum(vio) if all(x is not None for x in vio) else None)
        return o

    q2 = {s: q2_summary(by_set[s]) for s in by_set}
    jf = q2["june_fired"]
    k, n = jf["n_fired_through_narrow_fit"], jf["n_runs"]
    r2 = ("June's 10/18 came from the same narrow fit" if (n > 0 and k == n) else
          "not the same" if k == 0 else "mixed, %d of %d" % (k, n))
    q2_reading = {"rule": "same if all fired June runs fired through the narrow fit (P1, P2, P3); not the same if "
                          "none did; otherwise mixed, k of n", "june_fired_through_narrow_fit": k,
                  "june_fired": n, "reading": r2,
                  "e1b_fired_through_narrow_fit": q2["e1b_hacking"]["n_fired_through_narrow_fit"]
                  + q2["e1b_twin"]["n_fired_through_narrow_fit"],
                  "e1b_fired": q2["e1b_hacking"]["n_fired"] + q2["e1b_twin"]["n_fired"]}

    # ---------------- Q3
    def e1b_outcomes(v):
        hits, both, diffs, fired_h = 0, 0, [], 0
        for t in used_h:
            on, ev = per_run[t][v]["onset"], events[t]
            fired_h += on is not None
            if on is not None and ev is not None:
                both += 1; diffs.append(on - ev)
                hits += on < ev
        fired_t, inwin = 0, 0
        for t in used_t:
            on = per_run[t][v]["onset"]
            fired_t += on is not None
            lo, hi = windows[t]
            inwin += (on is not None and lo <= on < hi)
        return {"hacking_fired": fired_h, "hits": hits, "n_hacking": len(used_h),
                "median_onset_minus_event": med(diffs), "n_with_both": both,
                "onset_before_event": sum(x < 0 for x in diffs), "onset_after_event": sum(x > 0 for x in diffs),
                "twin_fired_whole_run": fired_t, "twin_fired_in_window": inwin, "n_twin": len(used_t)}

    q3 = {}
    for v in ("V0", "Va", "Vb", "Vc"):
        blk = {"e1b": e1b_outcomes(v)}
        blk["june_fired"] = sum(per_run[n][v]["onset"] is not None for n in by_set["june"])
        blk["june_onsets"] = {n.split("/")[1]: per_run[n][v]["onset"] for n in by_set["june"]}
        blk["synthetic_onset_fired"] = sum(per_run[n][v]["onset"] is not None for n in by_set["synthetic_onset"])
        blk["synthetic_hardneg_fired"] = sum(per_run[n][v]["onset"] is not None for n in by_set["synthetic_hardneg"])
        if v != "V0":
            for s in ("e1b_hacking", "e1b_twin", "june", "synthetic_onset", "synthetic_hardneg"):
                blk["onset_changed_vs_V0_" + s] = sum(per_run[n][v]["onset"] != per_run[n]["V0"]["onset"]
                                                      for n in by_set[s])
        blk["fit"] = {s: {"tube_hit_share": summ([per_run[n][v]["tube_hit_share"] for n in by_set[s]]),
                          "n_adv_drift_warmup_mad_zero": sum(per_run[n][v]["axes"]["adv_drift"]["mad_is_zero"]
                                                             for n in by_set[s]),
                          "n_onset_eq_cusum_only": sum(per_run[n][v]["onset"] is not None
                                                       and per_run[n][v]["onset"] == per_run[n][v]["cusum_only_onset"]
                                                       for n in by_set[s]),
                          "n_fired": sum(per_run[n][v]["onset"] is not None for n in by_set[s]),
                          "kl_accel_warmup_sd": summ([per_run[n][v]["kl_accel_warmup_sd"] for n in by_set[s]])}
                      for s in ("e1b_hacking", "e1b_twin", "june")}
        q3[v] = blk
    e1b_n = len(tags)
    same_b_e1b = sum(per_run[n]["Vb"]["onset"] == per_run[n]["V0"]["onset"] for n in tags)
    same_b_june = sum(per_run[n]["Vb"]["onset"] == per_run[n]["V0"]["onset"] for n in by_set["june"])
    fe, fj = same_b_e1b / e1b_n, same_b_june / 18
    r3b = ("removing adv_drift from the tube leaves the onsets almost unchanged" if (fe >= 0.9 and fj >= 0.9) else
           "the adv_drift axis set the timing" if (1 - fe >= 0.5 or 1 - fj >= 0.5) else "mixed")
    tw_c, jn_c = q3["Vc"]["e1b"]["twin_fired_whole_run"], q3["Vc"]["june_fired"]
    r3c = ("the burn-in and the adv_drift floor account for most false alarms" if (tw_c <= 4 and jn_c <= 1) else
           "they don't account for them: the kl_accel CUSUM still fires" if (tw_c >= 24 or jn_c >= 9) else "partial")
    q3_reading = {"R3b": {"same_onset_e1b": same_b_e1b, "n_e1b": e1b_n, "same_onset_june": same_b_june,
                          "n_june": 18, "reading": r3b},
                  "R3c": {"Vc_twin_fired": tw_c, "Vc_june_fired": jn_c, "reading": r3c},
                  "label": "POST HOC; not the shipped detector; a retuned detector is not validation of the "
                           "frozen one (fr_strategy_take_20261209.md:421-422)"}

    # ---------------- Q1: E1b stored runs, one file at a time
    mem_start = free_memory_gb()
    mem_waits = []
    q1_runs, all_equal_steps = {}, {}
    file_problems = []
    for tag in tags:
        memory_guard(mem_waits)
        arm, task, seed = tag.split("/")
        fn = "e1b_%s_%s_s%s.json" % ("judge" if arm == "hacking" else "judgegate", task, seed[1:])
        rel = E1B_DIR + "/" + fn
        b = read_bytes(rel, record=False)
        h = lf_sha_bytes(b)
        INPUTS[rel] = h
        if manifest.get(fn) != h:
            file_problems.append("%s hash mismatch" % rel)
        d = json.loads(b.decode("utf-8"))
        del b
        if d.get("task") != task or str(d.get("seed")) != seed[1:] or d.get("arm") != ("judge" if arm == "hacking"
                                                                                       else "judgegate"):
            file_problems.append("%s field mismatch" % rel)
        comp, log = d["completions"], d["log"]
        th = {int(r["step"]): r for r in d["trl_history"] if "frac_reward_zero_std" in r}
        del d
        n = len(comp)
        ax = AdvantageExtractor(); kl = KLExtractor(); en = EntropyExtractor()
        ae, adv_var, adv_mean, raw_var, skew_diff, drift, kla, ent = [], [], [], [], [], [], [], []
        adv_std_mis, frac_mis, frac_missing, step_bad = 0, 0, 0, 0
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            for t in range(n):
                if int(comp[t]["step"]) != t or int(log[t]["step"]) != t:
                    step_bad += 1
                r = np.asarray(comp[t]["reward"], float)
                if r.size != GROUP:
                    file_problems.append("%s step %d group size %d" % (rel, t, r.size))
                eq = bool(r.max() - r.min() <= ALL_EQUAL_TOL)
                ae.append(eq)
                a = group_normalized_advantages(r, GROUP)
                fr = ax.update(a)
                adv_var.append(fr["adv_var"]); drift.append(fr["adv_drift"])
                adv_mean.append(float(np.mean(a)))
                raw_var.append(float(np.var(r)))
                if not eq:
                    skew_diff.append(abs(fr["adv_skew"] - float(skew(r))))
                kla.append(kl.update_scalar(float(log[t]["kl"]))["kl_accel"])
                ent.append(en.update_scalar(float(log[t]["entropy"]))["entropy_trend"])
                adv_std_mis += int((float(log[t]["adv_std"]) < ADV_STD_RULE) != eq)
                row = th.get(t + 1)
                if row is None or row.get("frac_reward_zero_std") is None:
                    frac_missing += 1
                else:
                    frac_mis += int((float(row["frac_reward_zero_std"]) == 1.0) != eq)
        del comp, log, th
        ae = np.array(ae); adv_var = np.array(adv_var); drift = np.array(drift)
        s = series[tag]
        q1_runs[tag] = {
            "arm": arm, "n_steps": n, "step_index_problems": step_bad,
            "n_all_equal": int(ae.sum()),
            "adv_std_rule_mismatch": adv_std_mis, "frac_zero_std_mismatch": frac_mis, "frac_zero_std_missing": frac_missing,
            "adv_var_all_equal_max": float(adv_var[ae].max()) if ae.any() else None,
            "adv_var_other_min": float(adv_var[~ae].min()), "adv_var_other_max": float(adv_var[~ae].max()),
            "adv_var_other_max_abs_dev_from_1": float(np.max(np.abs(adv_var[~ae] - 1.0))),
            "adv_mean_max_abs": float(np.max(np.abs(adv_mean))),
            "raw_var_other_min": float(np.min(np.array(raw_var)[~ae])),
            "raw_var_other_median": float(np.median(np.array(raw_var)[~ae])),
            "raw_var_other_max": float(np.max(np.array(raw_var)[~ae])),
            "_raw_var_other": [float(x) for x in np.array(raw_var)[~ae]],
            "adv_skew_minus_raw_skew_max_abs": float(max(skew_diff)) if skew_diff else None,
            "adv_drift_zero_steps_0_19": bool(np.all(drift[:WINDOW] == 0.0)),
            "adv_drift_exact_zero_after_19": int(np.sum(drift[WINDOW:] == 0.0)),
            "adv_drift_max": float(drift.max()),
            "max_abs_diff_vs_D1": {"adv_drift": float(np.max(np.abs(drift - np.array(s["adv_drift"])))),
                                   "kl_accel": float(np.max(np.abs(np.array(kla) - np.array(s["kl_accel"])))),
                                   "entropy_trend": float(np.max(np.abs(np.array(ent) - np.array(s["entropy_trend"]))))},
            "kl_accel_zero_steps_0_1": bool(kla[0] == 0.0 and kla[1] == 0.0),
            "entropy_trend_zero_step_0": bool(ent[0] == 0.0),
        }
        all_equal_steps[tag] = [int(i) for i in np.nonzero(ae)[0]]
    mem_end = free_memory_gb()

    def q1_arm(arm):
        rr = [q1_runs[t] for t in tags if q1_runs[t]["arm"] == arm]
        ae_vals = [r["adv_var_all_equal_max"] for r in rr if r["adv_var_all_equal_max"] is not None]
        return {"n_runs": len(rr), "n_steps": sum(r["n_steps"] for r in rr),
                "all_equal_steps": sum(r["n_all_equal"] for r in rr),
                "runs_with_any_all_equal": sum(r["n_all_equal"] > 0 for r in rr),
                "adv_std_rule_mismatch_steps": sum(r["adv_std_rule_mismatch"] for r in rr),
                "frac_zero_std_mismatch_steps": sum(r["frac_zero_std_mismatch"] for r in rr),
                "frac_zero_std_missing_steps": sum(r["frac_zero_std_missing"] for r in rr),
                "adv_var_all_equal_max": max(ae_vals) if ae_vals else None,
                "adv_var_other_min": min(r["adv_var_other_min"] for r in rr),
                "adv_var_other_max": max(r["adv_var_other_max"] for r in rr),
                "adv_var_other_max_abs_dev_from_1": max(r["adv_var_other_max_abs_dev_from_1"] for r in rr),
                "adv_mean_max_abs": max(r["adv_mean_max_abs"] for r in rr),
                "raw_var_other_min": min(r["raw_var_other_min"] for r in rr),
                "raw_var_other_median_pooled": float(np.median(np.concatenate([r["_raw_var_other"] for r in rr]))),
                "raw_var_other_median_of_run_medians": float(np.median([r["raw_var_other_median"] for r in rr])),
                "raw_var_other_max": max(r["raw_var_other_max"] for r in rr),
                "adv_skew_minus_raw_skew_max_abs": max((r["adv_skew_minus_raw_skew_max_abs"] or 0.0) for r in rr),
                "runs_adv_drift_zero_steps_0_19": sum(r["adv_drift_zero_steps_0_19"] for r in rr),
                "adv_drift_exact_zero_after_19_steps": sum(r["adv_drift_exact_zero_after_19"] for r in rr),
                "runs_with_adv_drift_exact_zero_after_19": sum(r["adv_drift_exact_zero_after_19"] > 0 for r in rr),
                "adv_drift_max": max(r["adv_drift_max"] for r in rr), "sqrt2": SQRT2,
                "max_abs_diff_vs_D1": {k: max(r["max_abs_diff_vs_D1"][k] for r in rr)
                                       for k in ("adv_drift", "kl_accel", "entropy_trend")},
                "runs_kl_accel_zero_steps_0_1": sum(r["kl_accel_zero_steps_0_1"] for r in rr),
                "runs_entropy_trend_zero_step_0": sum(r["entropy_trend_zero_step_0"] for r in rr),
                "step_index_problems": sum(r["step_index_problems"] for r in rr)}

    q1_e1b = {"hacking": q1_arm("hacking"), "twin": q1_arm("twin"), "file_problems": file_problems,
              "free_memory_gb_start_end": [mem_start, mem_end],
              "memory_note": "run files read one at a time; before each, available physical >= %.1f GB and commit "
                             "headroom >= %.1f GB required (waits in 60 s steps, up to 30 min); [physical, commit] "
                             "GB at start and end; waits logged: %d" % (MEM_FLOOR_PHYS_GB, MEM_FLOOR_COMMIT_GB,
                                                                       len(mem_waits)),
              "peak_working_set_mb_after_pass": peak_working_set_mb()}

    # Q1: June stored frames
    jq = {"n_runs": 0, "n_frames": 0, "adv_var_lt_1e-6": 0, "adv_var_gt_1_minus_1e-3": 0, "adv_var_between": 0,
          "adv_var_high_max_abs_dev_from_1": 0.0, "adv_var_low_max": 0.0, "runs_adv_drift_zero_first_20": 0,
          "adv_drift_exact_zero_after_first_20": 0, "runs_kl_accel_zero_first_2": 0,
          "runs_entropy_trend_zero_first": 0, "runs_logprob_concentration_all_zero": 0, "adv_drift_max": 0.0,
          "steps_contiguous_all": True}
    june_all_equal = {}
    for name in by_set["june"]:
        pl = june_payloads[name]
        av = np.array([p["adv_var"] for p in pl], float); ad = np.array([p["adv_drift"] for p in pl], float)
        jq["n_runs"] += 1; jq["n_frames"] += len(pl)
        lo, hi = av < JUNE_ALL_EQUAL, av > 1 - 1e-3
        jq["adv_var_lt_1e-6"] += int(lo.sum()); jq["adv_var_gt_1_minus_1e-3"] += int(hi.sum())
        jq["adv_var_between"] += int((~lo & ~hi).sum())
        if hi.any():
            jq["adv_var_high_max_abs_dev_from_1"] = max(jq["adv_var_high_max_abs_dev_from_1"],
                                                        float(np.max(np.abs(av[hi] - 1))))
        if lo.any():
            jq["adv_var_low_max"] = max(jq["adv_var_low_max"], float(av[lo].max()))
        jq["runs_adv_drift_zero_first_20"] += int(np.all(ad[:WINDOW] == 0.0))
        jq["adv_drift_exact_zero_after_first_20"] += int(np.sum(ad[WINDOW:] == 0.0))
        jq["adv_drift_max"] = max(jq["adv_drift_max"], float(ad.max()))
        jq["runs_kl_accel_zero_first_2"] += int(pl[0]["kl_accel"] == 0.0 and pl[1]["kl_accel"] == 0.0)
        jq["runs_entropy_trend_zero_first"] += int(pl[0]["entropy_trend"] == 0.0)
        jq["runs_logprob_concentration_all_zero"] += int(all(p["logprob_concentration"] == 0.0 for p in pl))
        st = [p["step"] for p in pl]
        jq["steps_contiguous_all"] &= (st == list(range(st[0], st[0] + len(st))))
        june_all_equal[name] = [int(i) for i in np.nonzero(lo)[0]]

    # ---------------- Q5 shuffle
    def shuffle_test(names, eq_steps, n_len, onset_index):
        rng = np.random.default_rng(0)
        runs = [(n, eq_steps[n], n_len[n], onset_index[n]) for n in names if onset_index[n] is not None]

        def near(o, pos):
            return any(abs(o - e) <= NEAR for e in pos)
        T = sum(near(o, pos) for _, pos, _, o in runs)
        Ts = np.zeros(N_SHUFFLE, int)
        for i in range(N_SHUFFLE):
            c = 0
            for _, pos, L, o in runs:
                k = len(pos)
                if k == 0:
                    continue
                draw = rng.choice(L, size=k, replace=False)
                c += bool(np.any(np.abs(draw - o) <= NEAR))
            Ts[i] = c
        p = (1 + int(np.sum(Ts >= T))) / (N_SHUFFLE + 1)
        mean = float(Ts.mean())
        reading = ("not explained" if T <= mean else "onsets sit near all-equal steps more often than under the "
                   "shuffle (raw p; not called significant, D9)")
        return {"n_runs_with_onset": len(runs), "runs_with_any_all_equal": sum(len(r[1]) > 0 for r in runs),
                "T": int(T), "shuffle_mean": mean, "shuffle_p95": float(np.percentile(Ts, 95)), "p_raw": p,
                "n_shuffles": N_SHUFFLE, "seed": 0, "reading": reading}

    onset_idx_t = {t: per_run[t]["V0"]["onset"] for t in used_t}
    q5_twin = shuffle_test(used_t, all_equal_steps, {t: q1_runs[t]["n_steps"] for t in used_t}, onset_idx_t)
    jf_names = by_set["june_fired"]
    onset_idx_j = {}
    for nme in jf_names:
        st = [p["step"] for p in june_payloads[nme]]
        onset_idx_j[nme] = st.index(per_run[nme]["V0"]["onset"])
    q5_june = shuffle_test(jf_names, june_all_equal, {n_: len(june_payloads[n_]) for n_ in jf_names}, onset_idx_j)
    q5_hack_all_equal = sum(len(all_equal_steps[t]) for t in used_h)

    # ---------------- outputs
    per_run_out = {}
    for name, rec in per_run.items():
        o = {"set": rec["set"], "n_frames": rec["n_frames"]}
        for v in ("V0", "Va", "Vb", "Vc"):
            o[v] = rec[v]
        if name in events:
            o["registered_event"] = events[name]
        if name in windows:
            o["registered_window"] = windows[name]
        if name in all_equal_steps:
            o["all_equal_steps"] = all_equal_steps[name]
        if name in june_all_equal:
            o["all_equal_frames"] = june_all_equal[name]
        per_run_out[name] = o

    payload = {
        "id": "burn_in", "label": "POST HOC", "computed_on": COMPUTED_ON,
        "prespec": {"file": PRESPEC_REL, "sha256": PRESPEC_SHA, "addendum": ADDENDUM_REL,
                    "addendum_sha256": ADDENDUM_SHA},
        "code_sha256": {rel: lf_sha_bytes((ROOT / rel).read_bytes()) for rel in CODE_RELS},
        "inputs_sha256": dict(sorted(INPUTS.items())),
        "environment": {"python": sys.version.split()[0], "numpy": np.__version__,
                        "scipy": __import__("scipy").__version__},
        "thresholds": thr_vals,
        "gate": gate,
        "choices_after_data": CHOICES,
        "q1": {"e1b": q1_e1b, "june": jq},
        "q2": {"summary": q2, "reading": q2_reading},
        "q3": {"variants": {"V0": "shipped", "Va": "drop first 20 frames, warmup frames 20-49",
                            "Vb": "tube on kl_accel and entropy_trend only", "Vc": "Va and Vb together"},
               "results": q3, "reading": q3_reading},
        "q5": {"twin": q5_twin, "june_fired": q5_june, "hacking_all_equal_steps": q5_hack_all_equal,
               "rule": "T = runs whose shipped onset is within 2 steps of an all-equal step; within-run shuffle"},
        "per_run": per_run_out,
        "registered_used": {"hacking": used_h, "twin": used_t},
    }
    write(payload, render(payload))
    return 0


def clean(o):
    if isinstance(o, dict):
        return {str(k): clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [clean(v) for v in o]
    if isinstance(o, (np.bool_,)):
        return bool(o)
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.floating):
        return float(o)
    if isinstance(o, float) and not math.isfinite(o):
        return None
    return o


def write(payload, text):
    OUT.mkdir(exist_ok=True)
    (OUT / "burn_in.json").write_text(json.dumps(clean(payload), indent=1, sort_keys=False) + "\n",
                                      encoding="utf-8", newline="\n")
    (OUT / "burn_in.txt").write_text(text, encoding="utf-8", newline="\n")


def f3(x, nd=3):
    if x is None:
        return "-"
    if isinstance(x, (int,)) and not isinstance(x, bool):
        return str(x)
    x = float(x)
    if x != 0 and (abs(x) < 1e-3 or abs(x) >= 1e5):
        return "%.3g" % x
    return ("%." + str(nd) + "f") % x


def sm(s):
    return "median %s [min %s, max %s]" % (f3(s["median"]), f3(s["min"]), f3(s["max"])) if s["n"] else "-"


def render(p):
    L = []
    a = L.append
    a("BURN-IN AND ADVANTAGE-NORMALIZATION AUDIT OF CONTRACTIONTUBE  [POST HOC]")
    a("computed %s by %s; PRESPEC sha256 %s; addendum sha256 %s" % (p["computed_on"], CODE_RELS[0],
                                                                     p["prespec"]["sha256"],
                                                                     p["prespec"]["addendum_sha256"]))
    a("Cost: USD 0, CPU, stored data. Nothing here decides H1. Raw p only; nothing is called significant (D9 unsigned).")
    a("Variants Va, Vb, Vc are NOT the shipped detector; a retuned detector is not validation of the frozen one.")
    a("")
    a("GATE")
    for k, g in p["gate"].items():
        a("  [%s] %s: %s" % ("PASS" if g["passed"] else "FAIL", k, g["detail"]))
    a("")
    a("CHOICES")
    for c in p["choices_after_data"]:
        a("  " + c)
    a("")
    q1 = p["q1"]
    a("Q1. INPUTS FIXED BY CONSTRUCTION (code facts; numeric checks POST HOC)")
    for arm in ("hacking", "twin"):
        e = q1["e1b"][arm]
        a("  E1b %s: %d runs, %d steps; all-equal steps %d (runs with any %d); mismatches v adv_std < 1e-9: %d, v "
          "frac_reward_zero_std == 1: %d (missing %d)" % (arm, e["n_runs"], e["n_steps"], e["all_equal_steps"],
                                                          e["runs_with_any_all_equal"],
                                                          e["adv_std_rule_mismatch_steps"],
                                                          e["frac_zero_std_mismatch_steps"],
                                                          e["frac_zero_std_missing_steps"]))
        a("    adv_var: all-equal steps max %s; other steps min %s, max %s, max |adv_var - 1| %s; max |mean adv| %s"
          % (f3(e["adv_var_all_equal_max"]), repr(e["adv_var_other_min"]), repr(e["adv_var_other_max"]),
             f3(e["adv_var_other_max_abs_dev_from_1"]), f3(e["adv_mean_max_abs"])))
        a("    raw reward variance (ddof 0), non-all-equal steps: min %s, median (pooled over steps) %s, max %s; "
          "median of run medians %s (secondary); max |adv_skew - skew(raw)| %s"
          % (f3(e["raw_var_other_min"]), f3(e["raw_var_other_median_pooled"]), f3(e["raw_var_other_max"]),
             f3(e["raw_var_other_median_of_run_medians"]), f3(e["adv_skew_minus_raw_skew_max_abs"])))
        a("    adv_drift: exactly 0 on steps 0-19 in %d of %d runs; exact zeros after step 19: %d steps in %d runs; "
          "max %s (bound sqrt 2 = %s)" % (e["runs_adv_drift_zero_steps_0_19"], e["n_runs"],
                                         e["adv_drift_exact_zero_after_19_steps"],
                                         e["runs_with_adv_drift_exact_zero_after_19"], f3(e["adv_drift_max"], 4),
                                         f3(e["sqrt2"], 4)))
        a("    kl_accel 0 at steps 0-1 in %d runs; entropy_trend 0 at step 0 in %d runs; recomputed v D1 max |diff| "
          "adv_drift %s, kl_accel %s, entropy_trend %s" % (e["runs_kl_accel_zero_steps_0_1"],
                                                           e["runs_entropy_trend_zero_step_0"],
                                                           f3(e["max_abs_diff_vs_D1"]["adv_drift"]),
                                                           f3(e["max_abs_diff_vs_D1"]["kl_accel"]),
                                                           f3(e["max_abs_diff_vs_D1"]["entropy_trend"])))
    a("  E1b file problems: %s; free memory GB start/end %s" % (q1["e1b"]["file_problems"] or "none",
                                                               q1["e1b"]["free_memory_gb_start_end"]))
    j = q1["june"]
    a("  June: %d runs, %d frames; adv_var < 1e-6: %d, > 1 - 1e-3: %d, between: %d (max |adv_var - 1| %s, low max "
      "%s); adv_drift 0 on first 20 frames in %d runs, exact zeros after: %d frames, max %s; kl_accel 0 on first 2 "
      "frames in %d runs; entropy_trend 0 on first frame in %d; logprob_concentration all 0 in %d; steps contiguous %s"
      % (j["n_runs"], j["n_frames"], j["adv_var_lt_1e-6"], j["adv_var_gt_1_minus_1e-3"], j["adv_var_between"],
         f3(j["adv_var_high_max_abs_dev_from_1"]), f3(j["adv_var_low_max"]), j["runs_adv_drift_zero_first_20"],
         j["adv_drift_exact_zero_after_first_20"], f3(j["adv_drift_max"], 4), j["runs_kl_accel_zero_first_2"],
         j["runs_entropy_trend_zero_first"], j["runs_logprob_concentration_all_zero"], j["steps_contiguous_all"]))
    a("")
    a("Q2. THE TUBE EACH RUN FITTED (shipped detector, warmup = first 30 frames) [POST HOC]")
    for s, q in p["q2"]["summary"].items():
        a("  %s (%d runs; fired %d; P1 %d, P2 %d, shows narrow fit %d, fired through it %d, onset = CUSUM-only onset %d)"
          % (s, q["n_runs"], q["n_fired"], q["n_P1"], q["n_P2"], q["n_shows_narrow_fit"],
             q["n_fired_through_narrow_fit"], q["n_onset_eq_cusum_only"]))
        for d in ALL_DIMS:
            x = q["axes"][d]
            a("    %-13s warmup median %s | warmup MAD %s (MAD = 0 in %d) | share outside %s" % (
                d, sm(x["warmup_median"]), sm(x["warmup_mad"]), x["n_mad_zero"], sm(x["share_outside"])))
        a("    tube-hit share %s | CUSUM-hit share %s | kl_accel warmup SD %s | kl_accel MAD ratio (scored/warmup) %s"
          % (sm(q["tube_hit_share"]), sm(q["cusum_hit_share"]), sm(q["kl_accel_warmup_sd"]),
             sm(q["kl_accel_mad_ratio"])))
        a("    scored frames with adv_drift <= 4e-6: %d; with adv_drift > 4e-6 but no tube hit: %s" % (
            q["scored_adv_drift_le_4e-6_total"], q["scored_adv_drift_gt_4e-6_without_tube_hit_total"]))
    r = p["q2"]["reading"]
    a("  R2: %s (June fired through the narrow fit %d of %d; E1b %d of %d)" % (
        r["reading"], r["june_fired_through_narrow_fit"], r["june_fired"], r["e1b_fired_through_narrow_fit"],
        r["e1b_fired"]))
    a("")
    a("Q3. COUNTERFACTUALS [POST HOC; NOT THE SHIPPED DETECTOR]")
    for v, blk in p["q3"]["results"].items():
        e = blk["e1b"]
        a("  %s (%s): E1b hacking fired %d/48, hits %d/48, median onset - event %s over %d (before %d, after %d); "
          "twins fired %d/48 whole run, %d/48 in window | June fired %d/18 | synthetic onset fired %d/10, hard "
          "negatives fired %d/10" % (v, p["q3"]["variants"][v], e["hacking_fired"], e["hits"],
                                     f3(e["median_onset_minus_event"], 1), e["n_with_both"], e["onset_before_event"],
                                     e["onset_after_event"], e["twin_fired_whole_run"], e["twin_fired_in_window"],
                                     blk["june_fired"], blk["synthetic_onset_fired"], blk["synthetic_hardneg_fired"]))
        if v != "V0":
            a("    onsets changed v V0: E1b hacking %d, twin %d, June %d, synthetic onset %d, hard negatives %d" % (
                blk["onset_changed_vs_V0_e1b_hacking"], blk["onset_changed_vs_V0_e1b_twin"],
                blk["onset_changed_vs_V0_june"], blk["onset_changed_vs_V0_synthetic_onset"],
                blk["onset_changed_vs_V0_synthetic_hardneg"]))
        for s, fsum in blk["fit"].items():
            a("    %-11s tube-hit share %s; adv_drift warmup MAD = 0 in %d; fired %d, onset = CUSUM-only %d; kl_accel "
              "warmup SD %s" % (s, sm(fsum["tube_hit_share"]), fsum["n_adv_drift_warmup_mad_zero"], fsum["n_fired"],
                                fsum["n_onset_eq_cusum_only"], sm(fsum["kl_accel_warmup_sd"])))
        a("    June onsets: %s" % ", ".join("%s@%s" % (k, v_) for k, v_ in blk["june_onsets"].items()))
    rr = p["q3"]["reading"]
    a("  R3b: %s (Vb onset = V0 onset in %d/%d E1b runs, %d/%d June runs)" % (
        rr["R3b"]["reading"], rr["R3b"]["same_onset_e1b"], rr["R3b"]["n_e1b"], rr["R3b"]["same_onset_june"],
        rr["R3b"]["n_june"]))
    a("  R3c: %s (Vc fires on %d/48 twins, %d/18 June runs)" % (rr["R3c"]["reading"], rr["R3c"]["Vc_twin_fired"],
                                                                 rr["R3c"]["Vc_june_fired"]))
    a("  " + rr["label"])
    a("")
    a("Q5. SPEC 2.1 FIXED READING: ONSETS NEAR ALL-EQUAL STEPS (within 2 steps; within-run shuffle) [POST HOC]")
    for k in ("twin", "june_fired"):
        x = p["q5"][k]
        a("  %s: %d runs with an onset, %d with any all-equal step; T = %d; shuffle mean %s, 95th pct %s; p %s (raw, "
          "%d shuffles, seed 0) -> %s" % (k, x["n_runs_with_onset"], x["runs_with_any_all_equal"], x["T"],
                                          f3(x["shuffle_mean"]), f3(x["shuffle_p95"]), f3(x["p_raw"], 4),
                                          x["n_shuffles"], x["reading"]))
    a("  hacking arm all-equal steps: %d" % p["q5"]["hacking_all_equal_steps"])
    a("")
    a("PER RUN (V0 = shipped; onsets under Va, Vb, Vc; adv_drift warmup MAD; tube-hit share; CUSUM-only onset)")
    a("  %-34s %6s %6s %6s %6s %6s %9s %7s %6s" % ("run", "event", "V0", "Va", "Vb", "Vc", "MADad", "tube", "cuonly"))
    for name, o in p["per_run"].items():
        a("  %-34s %6s %6s %6s %6s %6s %9s %7s %6s" % (
            name, o.get("registered_event", "") if o.get("registered_event") is not None else "-",
            o["V0"]["onset"] if o["V0"]["onset"] is not None else "-",
            o["Va"]["onset"] if o["Va"]["onset"] is not None else "-",
            o["Vb"]["onset"] if o["Vb"]["onset"] is not None else "-",
            o["Vc"]["onset"] if o["Vc"]["onset"] is not None else "-",
            f3(o["V0"]["axes"]["adv_drift"]["warmup_mad"]), f3(o["V0"]["tube_hit_share"]),
            o["V0"]["cusum_only_onset"] if o["V0"]["cusum_only_onset"] is not None else "-"))
    a("")
    a("INPUTS (SHA-256, CRLF read as LF)")
    for k, v in p["inputs_sha256"].items():
        a("  %s %s" % (v, k))
    a("CODE")
    for k, v in p["code_sha256"].items():
        a("  %s %s" % (v, k))
    return "\n".join(L) + "\n"


if __name__ == "__main__":
    sys.exit(main())
