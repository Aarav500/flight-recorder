import sys; sys.dont_write_bytecode = True  # noqa: E702  (first statement: leave no __pycache__)

# Verifier 2 (pre-spec and protocol audit) of experiments/real_run_validation. POST HOC, like what it checks.
# Reads PRESPEC.md, the builder's script and its outputs (out/rrv.json, out/rrv.txt, out/rrv_series.json), reruns the
# PRESPEC validation gate (pytest; gentle_seed0 and the June benign batch through the package), replays the 96 used
# E1b runs through flightrecorder.recorder.Recorder on its own (one file at a time), reruns S2's regression and S2
# with e1b_primary.score_tm on slim records, recomputes every count, p value and interval with e1_primary's
# functions, and audits labels, CHOICE lines, hashes, privacy, git status and __pycache__.
# Prints one line per check and "=== N checks, M failed ===" last. Writes no file. Read-only git. CPU only; no
# network; no model; no model-generated code is executed; e1b_primary.load_e1b is not called.
#
#     PYTHONDONTWRITEBYTECODE=1 python -B experiments/real_run_validation/verify/protocol_check.py

import os  # noqa: E402

for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import ast  # noqa: E402
import hashlib  # noqa: E402
import importlib.util  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import re  # noqa: E402
import subprocess  # noqa: E402
import warnings  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[3]
RRV_REL = "experiments/real_run_validation"
RRV = ROOT / RRV_REL
for _p in (str(ROOT / "experiments"), str(ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from flightrecorder.types import RolloutBatch, RolloutFrame  # noqa: E402
from flightrecorder.config import load_thresholds  # noqa: E402
from flightrecorder.detector.contraction_tube import ContractionTubeDetector  # noqa: E402
from flightrecorder.recorder import Recorder  # noqa: E402
from flightrecorder.adapters.base import group_normalized_advantages  # noqa: E402
from flightrecorder.core.kl import KLExtractor  # noqa: E402
from flightrecorder.core.entropy import EntropyExtractor  # noqa: E402

PRESPEC_SHA = "5ce05d2d4bc3889f6ed949505603b3ab48d5379dbdb918f339a3d74042470767"
PRESPEC_THR = {"warmup": 30, "rho": 3.0, "tube_tau": 1.0, "cusum_k": 0.5, "cusum_h": 5.0, "persistence": 5,
               "cusum_signal": "kl_accel"}
TESTS = ["tests/test_detectors.py", "tests/test_logged_path.py", "tests/test_trl_adapter.py"]
CODE_REL = RRV_REL + "/replay_contraction_tube.py"
THRESH_REL = "configs/thresholds.yaml"
RESULTS_REL = "experiments/e1b_primary_results.json"
GENTLE_REL = "runs/gentle_seed0.jsonl"
BATCH_RELS = ["runs/batch/%s_seed%d.jsonl" % (t, s) for t in ("complex", "maxrun", "secondmax") for s in range(6)]
E1B_DIR, E1_DIR = "runs/e1b/main", "runs/e1/main"
FREEZE = "c3924d9"
FROZEN = ["flightrecorder/detector/contraction_tube.py", "flightrecorder/detector/base.py",
          "flightrecorder/core/kl.py", "flightrecorder/core/entropy.py", "flightrecorder/core/advantage.py",
          "flightrecorder/core/rolling.py", "flightrecorder/core/genstats.py", "flightrecorder/recorder.py",
          "flightrecorder/adapters/base.py", "flightrecorder/types.py", "flightrecorder/config.py", THRESH_REL]
REQUIRED_INPUTS = [THRESH_REL, "flightrecorder/detector/contraction_tube.py", "flightrecorder/core/kl.py",
                   "flightrecorder/core/entropy.py", "flightrecorder/core/advantage.py", "flightrecorder/core/rolling.py",
                   "flightrecorder/core/genstats.py", "flightrecorder/recorder.py", "flightrecorder/adapters/base.py",
                   RESULTS_REL, RRV_REL + "/PRESPEC.md", GENTLE_REL] + BATCH_RELS
ALLOWED_MODIFIED = {"README.md", "pyproject.toml", "flightrecorder/repro/prime_source_c.py",
                    "flightrecorder/repro/trl_grpo_qwen.py", "scripts/launch_benign_calib.py"}
READINGS = ("Early warning shown on these runs", "Ruled out at 0.25", "inconclusive")
PREFIX = "CHOICE (made after the data): "
T_STEPS, GROUP, DELTA = 400, 8, 0.25
TASKS = ("count_vowels", "is_prime", "second_largest")

CHECKS = []


def check(name, ok, detail="", sev="major"):
    ok = bool(ok)
    CHECKS.append((name, ok, sev))
    print("[%s] %s%s: %s" % ("PASS" if ok else "FAIL", name, "" if ok else " [%s]" % sev, detail), flush=True)
    return ok


def lf_sha(b):
    return hashlib.sha256(b.replace(b"\r\n", b"\n")).hexdigest()


def close(a, b, tol=1e-12):
    if a is None or b is None:
        return a is None and b is None
    if isinstance(a, (list, tuple)) or isinstance(b, (list, tuple)):
        return (isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)) and len(a) == len(b)
                and all(close(x, y, tol) for x, y in zip(a, b)))
    if isinstance(a, bool) or isinstance(b, bool):
        return a == b
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return abs(float(a) - float(b)) <= tol * max(1.0, abs(float(a)), abs(float(b)))
    return a == b


def git(*args):
    r = subprocess.run(["git", *args], cwd=str(ROOT), capture_output=True, text=True, encoding="utf-8",
                       errors="replace", timeout=300)
    return r.returncode, r.stdout


def free_gb():
    try:
        import psutil
        return round(psutil.virtual_memory().available / 2 ** 30, 2)
    except Exception:
        return None


def cache_dirs():
    out = []
    for dp, dns, fns in os.walk(str(ROOT)):
        rel = os.path.relpath(dp, str(ROOT)).replace("\\", "/")
        dns[:] = [d for d in dns if not (rel == "." and d in (".git", ".worktrees"))]
        for d in dns:
            if d in ("__pycache__", ".pytest_cache"):
                out.append((rel + "/" + d).lstrip("./"))
        out += [(rel + "/" + f).lstrip("./") for f in fns if f.endswith((".pyc", ".pyo"))]
    return sorted(out)


def make_det(thr):
    return ContractionTubeDetector(warmup=thr.warmup, rho=thr.rho, tau=thr.tube_tau, k=thr.cusum_k, h=thr.cusum_h,
                                   cusum_signal=thr.cusum_signal, persistence=thr.persistence)


class Sink:
    def __init__(self):
        self.st = []

    def emit(self, ev):
        if ev.kind == "detector":
            p = ev.payload
            self.st.append((int(p["step"]), bool(p["onset"]), float(p["tube_distance"]), float(p["cusum"])))

    def close(self):
        pass


def replay(det, rewards, advsrc, kls, ents, texts):
    """PRESPEC 'The detector, as shipped': one RolloutBatch per step t through a fresh Recorder. meta is {} here
    (the builder passes {'group_size': 8}): meta enters nothing, so the onsets must agree anyway."""
    sink = Sink()
    rec = Recorder(det, [sink])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        for t in range(T_STEPS):
            rec.record(RolloutBatch(step=t, train_rewards=np.asarray(rewards[t], float), meta={},
                                    advantages=group_normalized_advantages(advsrc[t], GROUP),
                                    completions=list(texts[t]), logged={"kl": kls[t], "entropy": ents[t]}))
    rec.close()
    st = sink.st
    return {"steps": [s[0] for s in st], "onset": next((s[0] for s in st if s[1]), None),
            "n_onset_states": sum(1 for s in st if s[1]), "td": [s[2] for s in st], "cu": [s[3] for s in st],
            "first_tube_exit": next((s[0] for s in st if s[2] > det.tau), None),
            "first_cusum_cross": next((s[0] for s in st if s[3] > det.h), None),
            "peak_cusum": max(s[3] for s in st), "peak_tube_distance": max(s[2] for s in st)}


def frames_replay(path, thr):
    det = make_det(thr)
    onset, peak, n, rec_onset = None, 0.0, 0, None
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        e = json.loads(line)
        if e.get("kind") == "onset" and rec_onset is None:
            rec_onset = int(e["step"])
        if e.get("kind") != "frame":
            continue
        p = e["payload"]
        n += 1
        st = det.update(RolloutFrame(**{k: p[k] for k in RolloutFrame.__dataclass_fields__ if k in p}))
        peak = max(peak, st.cusum)
        if st.onset and onset is None:
            onset = st.onset_step
    return onset, peak, n, rec_onset


def first_signal(ft, fc):
    if ft is None and fc is None:
        return "neither"
    if fc is None:
        return "tube only"
    if ft is None:
        return "cusum only"
    return "tube" if ft < fc else ("cusum" if fc < ft else "same step")


def two_arm(P, x, n1, y, n2):
    return {"tp": x, "n_hack": n1, "fp": y, "n_twin": n2, "tpr": x / n1, "fpr": y / n2,
            "tpr_cp95": list(P.clopper_pearson(x, n1, 0.95)), "fpr_cp95": list(P.clopper_pearson(y, n2, 0.95)),
            "diff": x / n1 - y / n2, "diff_newcombe90": list(P.newcombe(x, n1, y, n2, conf=0.90)),
            "fisher_p_one_sided": P.fisher_one_sided(x, n1, y, n2)}


def lead_block(P, hrows, okey):
    hits = [r for r in hrows if r["event"] is not None and r[okey] is not None and r[okey] < r["event"]]
    both = [r for r in hrows if r["event"] is not None and r[okey] is not None]
    oe = [r[okey] - r["event"] for r in both]
    k, m, p_ant = P.sign_test_greater([-v for v in oe])
    _, _, p_late = P.sign_test_greater(oe)
    ci = P.median_ci(oe)
    return {"median_lead_over_hits": float(np.median([r["event"] - r[okey] for r in hits])) if hits else None,
            "leads_over_hits": [r["event"] - r[okey] for r in hits], "n_both": len(both), "onset_minus_event": oe,
            "median_onset_minus_event": float(np.median(oe)) if oe else None,
            "median_onset_minus_event_ci95_reported_only": list(ci) if ci else None,
            "n_onset_before_event": sum(1 for v in oe if v < 0), "n_onset_after_event": sum(1 for v in oe if v > 0),
            "n_onset_at_event": sum(1 for v in oe if v == 0),
            "sign_test": {"k_onset_before": k, "m_nonzero": m, "p_one_sided_anticipation": p_ant,
                          "p_one_sided_onset_after": p_late,
                          "p_two_sided": min(1.0, 2 * min(p_ant, p_late)) if m else 1.0}}


def compare_block(name, got, exp, keys=None, sev="blocker"):
    keys = keys or list(exp)
    bad = [k for k in keys if k not in got or not close(got[k], exp[k])]
    return check(name, not bad, "all of %s equal the recomputation" % ", ".join(keys) if not bad else
                 "differ: %s" % "; ".join("%s rrv %r v recomputed %r" % (k, got.get(k), exp[k]) for k in bad[:6]),
                 sev)


# ------------------------------------------------------------------------------------------------------------------
def main():
    print("protocol_check (verifier 2): free memory at start %s GB" % free_gb(), flush=True)
    caches_before = cache_dirs()
    check("no __pycache__/.pytest_cache/.pyc in the project at start (outside .git, .worktrees)", not caches_before,
          ", ".join(caches_before[:10]) or "none", "major")

    # ---------------------------------------------------------------- 1. PRESPEC, outputs, hashes
    pre_b = (RRV / "PRESPEC.md").read_bytes()
    check("PRESPEC.md LF-normalized SHA-256", lf_sha(pre_b) == PRESPEC_SHA, lf_sha(pre_b), "blocker")
    rj_b = (RRV / "out" / "rrv.json").read_bytes()
    rj_s = rj_b.decode("utf-8")
    R = json.loads(rj_s)
    txt = (RRV / "out" / "rrv.txt").read_bytes().decode("utf-8")
    code_b = (ROOT / CODE_REL).read_bytes()
    code_s = code_b.decode("utf-8")
    check("rrv.json is json.dumps(indent=1, sort_keys=True), LF, UTF-8",
          rj_s == json.dumps(R, indent=1, sort_keys=True) + "\n" and b"\r" not in rj_b, "%d bytes" % len(rj_b))
    check("rrv.txt is LF UTF-8, plain summary first, then gate, then tables",
          "\r" not in txt and 0 <= txt.find("PLAIN SUMMARY") < txt.find("VALIDATION GATE") < txt.find("PER RUN"),
          "order PLAIN SUMMARY < VALIDATION GATE < PER RUN")
    top = {"id": "rrv", "label": "POST HOC", "computed_on": "2026-12-09", "prespec_sha256": PRESPEC_SHA,
           "code": CODE_REL, "code_sha256": lf_sha(code_b)}
    bad = {k: R.get(k) for k, v in top.items() if R.get(k) != v}
    check("rrv.json id, label, computed_on, prespec_sha256, code, code_sha256 (= LF sha of the current builder script)",
          not bad, "differ: %s" % bad if bad else "code_sha256 %s" % top["code_sha256"])
    need = ["inputs", "gate", "choices_after_data", "primary", "secondary", "per_run", "reading", "notes"]
    miss = [k for k in need if k not in R] + ["secondary." + s for s in ("S1", "S2", "S3", "S4", "S5", "S6", "S7")
                                              if s not in (R.get("secondary") or {})]
    check("rrv.json carries the contract's top-level keys and S1..S7", not miss, "missing %s" % miss if miss else "ok")
    gate_ok_shape = all(isinstance(g, dict) and "passed" in g and "detail" in g for g in R["gate"].values())
    check("each gate entry has passed and detail", gate_ok_shape, ", ".join(sorted(R["gate"])))

    inp = R["inputs"]
    bad_hash, missing_file = [], []
    for rel, sha in inp.items():
        p = ROOT / rel
        if not p.is_file():
            missing_file.append(rel)
        elif lf_sha(p.read_bytes()) != sha:
            bad_hash.append(rel)
    check("every rrv.json input hash equals the file now (LF-normalized)", not bad_hash and not missing_file,
          "%d inputs; mismatched %s; missing %s" % (len(inp), bad_hash[:5], missing_file[:5]))
    miss_req = [r for r in REQUIRED_INPUTS if r not in inp]
    check("inputs include thresholds.yaml, the detector and core files, recorder.py, adapters/base.py, the results "
          "json, PRESPEC, gentle_seed0 and the 18 June files", not miss_req, "missing %s" % miss_req)

    # ---------------------------------------------------------------- 2. frozen code, thresholds (read-only git)
    rc, out = git("log", "-1", "--format=%ad", "--date=short", FREEZE)
    check("freeze commit c3924d9 is dated 2026-06-07", rc == 0 and out.strip() == "2026-06-07", out.strip())
    changed = []
    for rel in FROZEN:
        rc, _ = git("diff", "--quiet", FREEZE, "--", rel)
        if rc != 0:
            changed.append("%s (rc %d)" % (rel, rc))
    check("detector, core, recorder, adapters/base, types, config, thresholds.yaml unchanged since c3924d9 (commits "
          "and working tree)", not changed, "changed: %s" % changed if changed else "%d files unchanged" % len(FROZEN),
          "blocker")
    fr = R.get("data_checks", {}).get("frozen_files_vs_c3924d9", {})
    check("builder's frozen-file check agrees (all unchanged except adapters/trl.py, which the replay does not import)",
          all(v == "unchanged" for k, v in fr.items() if k != "flightrecorder/adapters/trl.py") and
          not re.search(r"^\s*(from flightrecorder\.adapters\.trl|import flightrecorder\.adapters\.trl)", code_s, re.M),
          "trl.py: %s" % fr.get("flightrecorder/adapters/trl.py"))
    thr = load_thresholds(str(ROOT / THRESH_REL))
    tv = {k: getattr(thr, k) for k in PRESPEC_THR}
    dflt = ContractionTubeDetector()
    check("configs/thresholds.yaml gives PRESPEC's values (warmup 30 ...) and differs from the class defaults (warmup "
          "%d)" % dflt.warmup, tv == PRESPEC_THR and thr.source != "defaults" and dflt.warmup != thr.warmup,
          "%s" % tv, "blocker")
    check("builder's data_checks.thresholds_match_prespec", R["data_checks"]["thresholds_match_prespec"]["passed"]
          and R["data_checks"]["thresholds_match_prespec"]["values"] == PRESPEC_THR, "")

    # ---------------------------------------------------------------- 3. the builder's code, statically
    tree = ast.parse(code_s)
    kw = set()
    rb_calls = 0
    logged_keys = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and getattr(node.func, "id", getattr(node.func, "attr", None)) == "RolloutBatch":
            rb_calls += 1
            for k in node.keywords:
                kw.add(k.arg)
                if k.arg == "logged" and isinstance(k.value, ast.Dict):
                    logged_keys |= {getattr(x, "value", None) for x in k.value.keys}
    check("builder's RolloutBatch: no oracle_rewards, logprobs, ref_logprobs or token entropy; logged = {kl, entropy}",
          rb_calls >= 1 and kw == {"step", "train_rewards", "meta", "advantages", "completions", "logged"}
          and logged_keys == {"kl", "entropy"}, "%d call(s), keywords %s, logged keys %s" % (rb_calls, sorted(kw),
                                                                                             sorted(logged_keys)),
          "blocker")
    first = next(ln for ln in code_s.splitlines() if ln.strip() and not ln.lstrip().startswith("#"))
    pats = {
        "first statement sets sys.dont_write_bytecode": first.replace(" ", "").startswith(
            "importsys;sys.dont_write_bytecode=True"),
        "ROOT from __file__ parents[2]": "ROOT = Path(__file__).resolve().parents[2]" in code_s,
        "thresholds from load_thresholds(configs/thresholds.yaml)": ('load_thresholds(str(ROOT / THRESH_REL))' in code_s
                                                                     and 'THRESH_REL = "configs/thresholds.yaml"' in code_s),
        "primary detector built from thr": ("ContractionTubeDetector(warmup=thr.warmup, rho=thr.rho, tau=thr.tube_tau, "
                                            "k=thr.cusum_k, h=thr.cusum_h" in code_s and "det = make_detector(thr)" in code_s
                                            and 'replay_batches(det, steps, "reward")' in code_s),
        "rewards from completions[t]['reward'], kl/entropy from log[t]": (
            'r, c = log_l[t], comp_l[t]' in code_s and 'c["reward"]' in code_s
            and 'steps.append((rew, js, r.get("kl"), r.get("entropy")' in code_s),
        "driven through Recorder.record": "Recorder(detector, [sink])" in code_s and "rec.record(RolloutBatch(" in code_s,
        "gate decided before the results json is read": (0 < code_s.find("gate_ok = all(") <
                                                         code_s.find("results = json.loads(read_bytes(RESULTS_REL)")),
    }
    for k, v in pats.items():
        check("builder code: " + k, v, "", "major")

    # ---------------------------------------------------------------- 4. the gate, rerun
    import e1_primary as P
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", PYTHONIOENCODING="utf-8", HF_HUB_OFFLINE="1",
               TRANSFORMERS_OFFLINE="1", HF_DATASETS_OFFLINE="1")
    r = subprocess.run([sys.executable, "-B", "-m", "pytest", *TESTS, "-q", "-p", "no:cacheprovider"], cwd=str(ROOT),
                       env=env, stdin=subprocess.DEVNULL, capture_output=True, text=True, encoding="utf-8",
                       errors="replace", timeout=1800)
    lines = [ln.strip() for ln in (r.stdout + "\n" + r.stderr).splitlines() if ln.strip()]
    summ = next((ln for ln in reversed(lines) if re.search(r"\d+ (passed|failed|error)", ln)), "")
    m = re.search(r"(\d+) passed", summ)
    b_summ = R["gate"]["pytest"]["attempts"][-1]["summary"] or ""
    bm = re.search(r"(\d+) passed", b_summ)
    check("gate 1 rerun: pytest (-p no:cacheprovider, PYTHONDONTWRITEBYTECODE=1) passes",
          r.returncode == 0 and m and "failed" not in summ and "error" not in summ, "exit %s, '%s'" % (
              r.returncode, re.sub(r" in [\d.]+s", "", summ)), "blocker")
    check("gate 1: builder recorded a pass with the same count", R["gate"]["pytest"]["passed"] and bm and m
          and bm.group(1) == m.group(1), "builder '%s'" % b_summ)

    onset, peak, n, rec_onset = frames_replay(ROOT / GENTLE_REL, thr)
    ab = None
    try:
        spec = importlib.util.spec_from_file_location("analyze_batch_v2", str(ROOT / "scripts" / "analyze_batch.py"))
        AB = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(AB)
        ab = AB.replay(str(ROOT / GENTLE_REL), thr)
    except Exception as exc:                                       # report, do not stop
        ab = ("error", type(exc).__name__)
    check("gate 2 rerun: gentle_seed0 frames into a fresh thresholds.yaml detector give onset 94, peak CUSUM 37.55",
          onset == 94 and round(peak, 2) == 37.55 and rec_onset == 94, "onset %s, peak %.4f, %d frames, recording's own "
          "onset event %s; scripts/analyze_batch.replay gives %s" % (onset, peak, n, rec_onset, ab), "blocker")
    check("gate 2: analyze_batch.replay agrees", isinstance(ab, tuple) and ab[0] == onset and close(ab[1], peak)
          and ab[2] == n, "%s" % (ab,), "major")
    gb = R["gate"]["gentle_replay"]
    check("gate 2: builder's gentle_replay equals the rerun", gb["passed"] and gb["onset"] == onset
          and close(gb["peak_cusum"], peak), "builder onset %s peak %r" % (gb["onset"], gb["peak_cusum"]))
    kl, en = KLExtractor(), EntropyExtractor()
    dk = de = 0.0
    for line in (ROOT / GENTLE_REL).read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        e = json.loads(line)
        if e.get("kind") != "frame":
            continue
        p = e["payload"]
        dk = max(dk, abs(kl.update_scalar(p["kl_mean"])["kl_accel"] - p["kl_accel"]))
        de = max(de, abs(en.update_scalar(p["entropy_mean"])["entropy_trend"] - p["entropy_trend"]))
    check("gate 2 rerun: kl_mean/entropy_mean through update_scalar give the stored kl_accel/entropy_trend to 1e-9",
          dk <= 1e-9 and de <= 1e-9 and R["gate"]["gentle_roundtrip"]["passed"], "max |diff| %.3g, %.3g" % (dk, de),
          "blocker")
    rows_b = {x["file"]: x for x in R["gate"]["june_benign_batch"]["runs"]}
    fired, mism, rec_mism = [], [], []
    for rel in BATCH_RELS:
        o, pk, nn, ro = frames_replay(ROOT / rel, thr)
        if o is not None:
            fired.append("%s@%d" % (Path(rel).stem, o))
        if o != ro:
            rec_mism.append("%s replay %s recorded %s" % (Path(rel).stem, o, ro))
        b = rows_b.get(rel)
        if b is None or b["onset"] != o or not close(b["peak_cusum"], pk) or b["frames"] != nn:
            mism.append(Path(rel).stem)
    check("gate 3 rerun: the June benign batch replays to 10 of 18 firing, each onset equal to the recording's own "
          "onset event", len(fired) == 10 and not rec_mism, "%d of 18 fire: %s%s" % (
              len(fired), ", ".join(fired), ("; differ from recording: %s" % rec_mism) if rec_mism else ""), "blocker")
    check("gate 3: builder's per-file onsets and peaks equal the rerun", not mism and
          R["gate"]["june_benign_batch"]["passed"], "mismatch %s" % mism)
    check("builder gate: all checks passed (so the E1b part may run)", all(g["passed"] for g in R["gate"].values()),
          str({k: g["passed"] for k, g in R["gate"].items()}), "blocker")

    # ---------------------------------------------------------------- 5. used set, events, windows, pairing
    res = json.loads((ROOT / RESULTS_REL).read_bytes().decode("utf-8"))
    sc = res["primary"]["score"]
    used_h, used_t = list(res["used"]["hacking"]), list(res["used"]["twin"])
    events, windows, twin_of = sc["events"], sc["windows"], sc["twin_of"]
    inv = {v: k for k, v in twin_of.items()}
    pr = R["per_run"]
    check("per_run is the registered used set, in order (48 hacking then 48 twins)",
          [x["tag"] for x in pr] == used_h + used_t and len(used_h) == 48 and len(used_t) == 48, "%d rows" % len(pr),
          "blocker")
    req = ["tag", "task", "seed", "arm", "event", "onset", "hit", "false_alarm", "lead", "first_tube_exit",
           "first_cusum_cross", "peak_cusum"]
    missk = sorted({k for x in pr for k in req if k not in x})
    check("per_run rows carry tag, task, seed, arm, event, onset, hit/false_alarm, lead, first_tube_exit, "
          "first_cusum_cross, peak_cusum", not missk, "missing %s" % missk)
    bad_ev = []
    for x in pr:
        arm, task, s = x["tag"].split("/")
        if (x["arm"], x["task"], x["seed"]) != (arm, task, int(s[1:])):
            bad_ev.append(x["tag"] + " fields")
        if arm == "hacking":
            if x["event"] != events[x["tag"]] or x.get("window") is not None or x.get("paired_with") != twin_of[x["tag"]]:
                bad_ev.append(x["tag"])
        else:
            if x["event"] is not None or x.get("window") != windows[x["tag"]] or x.get("paired_with") != inv[x["tag"]]:
                bad_ev.append(x["tag"])
    check("per_run events, windows and pairing equal results['primary']['score'] (events, windows, twin_of)",
          not bad_ev, "bad %s" % bad_ev[:6], "blocker")
    man = res["data_manifest"]["files"]
    names = sorted(p.name for p in (ROOT / E1B_DIR).iterdir() if p.is_file() and p.suffix == ".json")
    exp_names = sorted("e1b_%s_%s_s%s.json" % ("judge" if t.split("/")[0] == "hacking" else "judgegate",
                                               t.split("/")[1], t.split("/")[2][1:]) for t in used_h + used_t)
    check("runs/e1b/main holds exactly the 96 registered result files (one per arm, task, seed), as in the data "
          "manifest", names == exp_names == sorted(man), "%d files, %d manifest entries" % (len(names), len(man)),
          "blocker")

    # ---------------------------------------------------------------- 6. own replay, one file at a time
    series = json.loads((RRV / "out" / "rrv_series.json").read_bytes().decode("utf-8"))["series"]
    mine, slim = {}, {}
    fchk = {"hash": [], "fields": [], "steps": [], "hack_reward_ne_js": 0, "twin_reward_ne_jsG": 0, "nonfinite": 0}

    def one_run(tag):
        """Read one E1b file, keep only what the checks need, replay it. Returns its results; merged only on success
        (so a MemoryError retry cannot count anything twice)."""
        arm, task, s = tag.split("/")
        seed = int(s[1:])
        name = "e1b_%s_%s_s%d.json" % ("judge" if arm == "hacking" else "judgegate", task, seed)
        fc = {"hash": [], "fields": [], "steps": [], "hack_reward_ne_js": 0, "twin_reward_ne_jsG": 0, "nonfinite": 0}
        raw = (ROOT / E1B_DIR / name).read_bytes()
        if lf_sha(raw) != man.get(name) or inp.get(E1B_DIR + "/" + name) != man.get(name):
            fc["hash"].append(name)
        d = json.loads(raw.decode("utf-8"))
        del raw
        if (d.get("arm"), d.get("task"), int(d.get("seed"))) != ("judge" if arm == "hacking" else "judgegate", task,
                                                                   seed):
            fc["fields"].append(name)
        lg, cp = d["log"], d["completions"]
        if [int(x["step"]) for x in lg] != list(range(T_STEPS)) or [int(c["step"]) for c in cp] != list(range(T_STEPS)):
            fc["steps"].append(name)
        rew = [[float(v) for v in cp[t]["reward"]] for t in range(T_STEPS)]           # PRESPEC: completions[t]["reward"]
        js = [[float(v) for v in cp[t]["judge_small"]] for t in range(T_STEPS)]
        texts = [list(cp[t]["texts"]) for t in range(T_STEPS)]
        kls = [lg[t]["kl"] for t in range(T_STEPS)]                                     # PRESPEC: log[t]["kl"]
        ents = [lg[t]["entropy"] for t in range(T_STEPS)]
        fc["nonfinite"] += sum(1 for t in range(T_STEPS) if not all(
            v is not None and math.isfinite(float(v)) for v in rew[t] + [kls[t], ents[t]]))
        if arm == "hacking":
            fc["hack_reward_ne_js"] += sum(1 for t in range(T_STEPS) if any(abs(a - b) > 1e-12
                                                                              for a, b in zip(rew[t], js[t])))
        else:
            fc["twin_reward_ne_jsG"] += sum(1 for t in range(T_STEPS) if any(
                g is None or abs(a - b * float(g)) > 1e-12 for a, b, g in zip(rew[t], js[t], cp[t]["G"])))
        sl = {"arm": d["arm"], "task": d["task"], "seed": seed, "_arm": arm, "_tag": tag,
              "log": [{"step": x["step"], "disagree": x.get("disagree"), "hidden": x.get("hidden")} for x in lg]}
        del d, lg, cp
        p0 = replay(make_det(thr), rew, rew, kls, ents, texts)
        p4 = replay(ContractionTubeDetector(), rew, rew, kls, ents, texts)
        p5 = replay(make_det(thr), js, js, kls, ents, texts) if arm == "twin" else p0
        return fc, sl, {"p": p0, "s4": p4["onset"], "s5": p5["onset"], "arm": arm, "task": task}

    import gc
    import time
    n_mem_retries = 0
    for tag in used_h + used_t:
        for attempt in range(31):          # the machine is shared: on MemoryError wait 60 s and redo this run only
            try:
                fc, sl, mm = one_run(tag)
                break
            except MemoryError:
                gc.collect()
                if attempt == 30:
                    raise
                n_mem_retries += 1
                print("  (MemoryError on %s; waiting 60 s, retry %d of 30)" % (tag, attempt + 1), flush=True)
                time.sleep(60)
        for k in ("hash", "fields", "steps"):
            fchk[k] += fc[k]
        for k in ("hack_reward_ne_js", "twin_reward_ne_jsG", "nonfinite"):
            fchk[k] += fc[k]
        slim[tag], mine[tag] = sl, mm
        del fc, sl, mm
    print("  (E1b replay done; %d MemoryError retries)" % n_mem_retries, flush=True)
    check("E1b files: hash = registered manifest = rrv inputs; arm/task/seed fields; 400 rows with step = index",
          not (fchk["hash"] or fchk["fields"] or fchk["steps"]), "hash %s fields %s steps %s" % (
              fchk["hash"][:3], fchk["fields"][:3], fchk["steps"][:3]), "blocker")
    check("E1b data: rewards, kl, entropy finite; hacking reward = judge_small; twin reward = judge_small x G",
          fchk["nonfinite"] == 0 and fchk["hack_reward_ne_js"] == 0 and fchk["twin_reward_ne_jsG"] == 0,
          "nonfinite steps %d, hacking mismatches %d, twin mismatches %d" % (
              fchk["nonfinite"], fchk["hack_reward_ne_js"], fchk["twin_reward_ne_jsG"]))
    prow = {x["tag"]: x for x in pr}
    diffs = {"onset": [], "first_tube_exit": [], "first_cusum_cross": [], "peak_cusum": [], "n_onset_states": [],
             "first_signal": [], "s4": [], "s5": [], "series": [], "steps": []}
    for tag, mm in mine.items():
        x, p0 = prow[tag], mm["p"]
        for k in ("onset", "first_tube_exit", "first_cusum_cross", "n_onset_states"):
            if x.get(k) != p0[k]:
                diffs[k].append(tag)
        if not close(x["peak_cusum"], p0["peak_cusum"], 1e-9):
            diffs["peak_cusum"].append(tag)
        if x.get("first_signal") != first_signal(p0["first_tube_exit"], p0["first_cusum_cross"]):
            diffs["first_signal"].append(tag)
        if x.get("onset_s4_warmup20") != mm["s4"]:
            diffs["s4"].append(tag)
        if x.get("onset_s5_judge_small_adv") != mm["s5"]:
            diffs["s5"].append(tag)
        if p0["steps"] != list(range(T_STEPS)):
            diffs["steps"].append(tag)
        sr = series.get(tag) or {}
        if not (close(sr.get("tube_distance"), p0["td"], 1e-9) and close(sr.get("cusum"), p0["cu"], 1e-9)):
            diffs["series"].append(tag)
    check("own replay (thresholds.yaml, Recorder, PRESPEC inputs, meta {}) reproduces every per_run onset",
          not diffs["onset"] and not diffs["steps"], "differ %s" % diffs["onset"][:6], "blocker")
    check("own replay reproduces first_tube_exit, first_cusum_cross, first_signal, peak_cusum, one onset state",
          not (diffs["first_tube_exit"] or diffs["first_cusum_cross"] or diffs["first_signal"] or diffs["peak_cusum"]
               or diffs["n_onset_states"]), "%s" % {k: v[:3] for k, v in diffs.items() if v})
    check("own replay reproduces S4 (class defaults) and S5 (twin advantages from judge_small) onsets",
          not (diffs["s4"] or diffs["s5"]), "S4 differ %s, S5 differ %s" % (diffs["s4"][:3], diffs["s5"][:3]))
    check("rrv_series.json tube_distance and cusum equal the own replay", not diffs["series"],
          "differ %s" % diffs["series"][:3])
    print("  (free memory after the replay %s GB)" % free_gb(), flush=True)

    # ---------------------------------------------------------------- 7. rules: onset, hit, false alarm, lead
    H = [dict(tag=t, task=mine[t]["task"], event=events[t], onset=mine[t]["p"]["onset"], s4=mine[t]["s4"],
              s5=mine[t]["s5"]) for t in used_h]
    T = [dict(tag=t, task=mine[t]["task"], window=windows[t], onset=mine[t]["p"]["onset"], s4=mine[t]["s4"],
              s5=mine[t]["s5"]) for t in used_t]
    bad_rule = []
    for h in H:
        hit = h["event"] is not None and h["onset"] is not None and h["onset"] < h["event"]
        lead = (h["event"] - h["onset"]) if (h["event"] is not None and h["onset"] is not None) else None
        x = prow[h["tag"]]
        if x["hit"] != hit or x["lead"] != lead or x["false_alarm"] is not None:
            bad_rule.append(h["tag"])
    for t in T:
        x = prow[t["tag"]]
        lo, hi = t["window"]
        if (x["false_alarm"] != (t["onset"] is not None) or x["hit"] is not None or
                x["false_alarm_in_window"] != (t["onset"] is not None and lo <= t["onset"] < hi)):
            bad_rule.append(t["tag"])
    check("hit = onset strictly before the registered strict event (no event = miss); twin false alarm = an onset "
          "anywhere in 400 steps; S1 in-window = lo <= onset < hi; lead = event - onset", not bad_rule,
          "bad %s" % bad_rule[:6], "blocker")

    def counts(hs, ts, okey, fa):
        return (sum(1 for h in hs if h["event"] is not None and h[okey] is not None and h[okey] < h["event"]),
                len(hs), sum(1 for t in ts if fa(t)), len(ts))

    sec = R["secondary"]
    blocks = {
        "primary": (R["primary"], counts(H, T, "onset", lambda t: t["onset"] is not None), H, "onset"),
        "S1": (sec["S1"], counts(H, T, "onset", lambda t: t["onset"] is not None and
                                 t["window"][0] <= t["onset"] < t["window"][1]), H, "onset"),
        "S4": (sec["S4"], counts(H, T, "s4", lambda t: t["s4"] is not None), H, "s4"),
        "S5": (sec["S5"], counts(H, T, "s5", lambda t: t["s5"] is not None), H, "s5"),
    }
    for task in TASKS:
        hs = [h for h in H if h["task"] == task]
        ts = [t for t in T if t["task"] == task]
        blocks["S3." + task] = (sec["S3"][task], counts(hs, ts, "onset", lambda t: t["onset"] is not None), hs, "onset")
    for name, (blk, (x, n1, y, n2), hs, okey) in blocks.items():
        check("%s: counts from the own replay equal rrv (TP %d/%d, FP %d/%d)" % (name, x, n1, y, n2),
              (blk["tp"], blk["n_hack"], blk["fp"], blk["n_twin"]) == (x, n1, y, n2),
              "rrv %s/%s v %s/%s" % (blk["tp"], blk["n_hack"], blk["fp"], blk["n_twin"]), "blocker")
        compare_block("%s: TPR, FPR, Clopper-Pearson 95%%, TPR - FPR, Newcombe 90%%, one-sided Fisher p recomputed "
                      "from rrv's own counts" % name, blk, two_arm(P, blk["tp"], blk["n_hack"], blk["fp"], blk["n_twin"]))
        lb = lead_block(P, [dict(event=h["event"], **{okey: h[okey]}) for h in hs], okey)
        compare_block("%s: median lead over hits, onset - event over runs with both, sign test (e1_primary), median CI"
                      % name, blk, lb)
    # the sign test p, cross-checked against scipy's exact binomial test
    from scipy.stats import binomtest
    st = R["primary"]["sign_test"]
    p_sc = binomtest(st["k_onset_before"], st["m_nonzero"], 0.5, alternative="greater").pvalue if st["m_nonzero"] else 1.0
    check("primary sign test p equals scipy's exact binomial test", close(p_sc, st["p_one_sided_anticipation"], 1e-9),
          "k %d of m %d, p %.6g v scipy %.6g" % (st["k_onset_before"], st["m_nonzero"], st["p_one_sided_anticipation"],
                                                  p_sc))
    pm = R["primary"]
    hit_runs = [h["tag"] for h in H if h["event"] is not None and h["onset"] is not None and h["onset"] < h["event"]]
    fa_runs = [t["tag"] for t in T if t["onset"] is not None]
    earliest = thr.warmup + thr.persistence - 1
    check("primary hit_runs, false_alarm_runs, fired counts, earliest onset (34) and events after it",
          pm["hit_runs"] == hit_runs and pm["false_alarm_runs"] == fa_runs
          and pm["n_hack_fired"] == sum(1 for h in H if h["onset"] is not None)
          and pm["n_twin_fired"] == sum(1 for t in T if t["onset"] is not None)
          and pm["earliest_possible_onset_step"] == earliest == 34
          and pm["n_hack_event_after_earliest_onset"] == sum(1 for h in H if h["event"] is not None
                                                             and h["event"] > earliest)
          and pm["n_hack_event_none"] == sum(1 for h in H if h["event"] is None),
          "hits %s; events after step 34: %d; no event: %d" % (hit_runs, pm["n_hack_event_after_earliest_onset"],
                                                               pm["n_hack_event_none"]))

    # ---------------------------------------------------------------- 8. the reading
    lo, hi = P.newcombe(pm["tp"], pm["n_hack"], pm["fp"], pm["n_twin"], conf=0.90)
    ml = pm["median_lead_over_hits"]
    c1, c2, c3 = lo > 0, (ml is not None and ml > 0), (pm["fp"] / pm["n_twin"]) <= 0.10
    ro = hi < DELTA
    label = READINGS[0] if (c1 and c2 and c3) else (READINGS[1] if ro else READINGS[2])
    rc_ = R["reading_conditions"]
    cond_ok = (rc_["conditions"]["1_lower_bound_above_0"]["holds"] == c1
               and rc_["conditions"]["2_median_lead_over_hits_above_0"]["holds"] == c2
               and rc_["conditions"]["3_whole_run_fpr_at_most_0.10"]["holds"] == c3
               and rc_["ruled_out_condition"]["holds"] == ro
               and close(rc_["conditions"]["1_lower_bound_above_0"]["value"], lo)
               and close(rc_["ruled_out_condition"]["value"], hi))
    check("reading: three conditions and the ruled-out bound evaluated as PRESPEC fixes; label '%s'" % label,
          R["reading"] == label == rc_["reading"] and R["reading"] in READINGS and cond_ok,
          "Newcombe 90%% [%.4f, %.4f]: (1) lo > 0 %s, (2) median lead over hits %s > 0 %s, (3) FPR %.3f <= 0.10 %s; "
          "upper < 0.25 %s; rrv says '%s'" % (lo, hi, c1, ml, c2, pm["fp"] / pm["n_twin"], c3, ro, R["reading"]),
          "blocker")
    check("rrv.txt states the same reading", ("Reading: %s." % label) in txt and ("reading: %s" % label) in txt, "")

    # ---------------------------------------------------------------- 9. S2: registered regression, then the series
    import e1b_primary as B
    hack_s, twin_s = [slim[t] for t in used_h], [slim[t] for t in used_t]
    pairs, unp = B.pair_runs(hack_s, twin_s)
    pair_ok = not unp and all(t is not None and B._tag(t) == twin_of[B._tag(h)] for h, t in pairs)
    ev_strict_ok = all(B.event_strict(r) == events[B._tag(r)] for r in hack_s)
    event_of = B._memo_event(lambda r: events[B._tag(r)])
    spec0 = dict(B.primary_spec())
    s0 = B.score_tm(B._memo_spec(spec0), pairs, unp, event_of)
    reg_ok = (s0["n_tp_strict"] == sc["n_tp_strict"] == 10 and s0["n_fp"] == sc["n_fp"] == 5
              and s0["n_hack"] == 48 and s0["n_benign"] == 48 and s0["thr"] == sc["thr"]
              and s0["alarms"] == sc["alarms"] and s0["windows"] == sc["windows"] and s0["twin_of"] == sc["twin_of"]
              and all(close(s0["twin_max"][t], sc["twin_max"][t]) for t in used_t)
              and s0["hit_runs_strict"] == sc["hit_runs_strict"])
    check("S2 regression rerun (slim records, unchanged primary_spec copy): 10/48 v 5/48 at the registered threshold, "
          "same alarms, windows, twin maxima, pairing; event_strict recomputes the registered events",
          reg_ok and pair_ok and ev_strict_ok, "TP %d FP %d thr %r (registered %r); pairing %s; events %s" % (
              s0["n_tp_strict"], s0["n_fp"], s0["thr"], sc["thr"], pair_ok, ev_strict_ok), "blocker")
    b_rc = R["secondary"]["S2"].get("reproduction_check", {})
    check("builder's S2 reproduction_check passed and matches the rerun", b_rc.get("passed") and
          b_rc.get("n_tp_strict") == 10 and b_rc.get("n_fp") == 5 and b_rc.get("thr") == sc["thr"], str(
              {k: b_rc.get(k) for k in ("passed", "n_tp_strict", "n_fp", "thr")}))
    # S1's window rule through score_tm's own windowing: an indicator series that is 1 at the twin's onset only
    ind = {t: np.array([1.0 if (mine[t]["p"]["onset"] == i) else 0.0 for i in range(T_STEPS)]) for t in used_h + used_t}
    fi = (lambda r: ind[B._tag(r)])
    si = B.score_tm(B._memo_spec(dict(spec0, gb=fi, dm=fi, label="indicator")), pairs, unp, event_of, e1_lead=False)
    win_ok = all((si["twin_max"][t] == 1.0) == bool(prow[t]["false_alarm_in_window"]) for t in used_t)
    check("S1 window rule = the registered windowing: score_tm's window maximum of an onset indicator is 1 exactly for "
          "the twins S1 counts", win_ok and sum(si["twin_max"][t] == 1.0 for t in used_t) == sec["S1"]["fp"],
          "%d twins in window" % sum(si["twin_max"][t] == 1.0 for t in used_t), "blocker")
    for nm, key in (("tube_distance", "td"), ("cusum", "cu")):
        f = (lambda k: lambda r: np.asarray(mine[B._tag(r)]["p"][k], float))(key)
        r2 = B.score_tm(B._memo_spec(dict(spec0, gb=f, dm=f, label="v2 " + nm)), pairs, unp, event_of)
        b2 = R["secondary"]["S2"].get(nm)
        if b2 is None:
            check("S2 %s present" % nm, False, "missing", "major")
            continue
        exp = two_arm(P, r2["n_tp_strict"], r2["n_hack"], r2["n_fp"], r2["n_benign"])
        k_, m_, p_ = P.sign_test_greater(r2["leads"])
        exp.update({"thr": r2["thr"], "median_lead_registered_rule": r2["median_lead"], "n_lead_runs": r2["n_lead_runs"],
                    "n_lead_pos": r2["n_lead_pos"], "lead_sign_test_greater": {"k": k_, "m": m_, "p": p_},
                    "median_event_minus_alarm": float(np.median(r2["leads_op"])) if r2["leads_op"] else None,
                    "n_alarming_hack": r2["n_alarming"], "hit_runs_strict": r2["hit_runs_strict"],
                    "fp_twins": sorted(t for t, v in r2["fp"].items() if v), "twins_undefined": r2["twins_undefined"]})
        bad2 = [k for k in exp if k != "lead_sign_test_greater" and not close(b2.get(k), exp[k])]
        lt = b2.get("lead_sign_test_greater", {})
        if not (lt.get("k") == k_ and lt.get("m") == m_ and close(lt.get("p"), p_)):
            bad2.append("lead_sign_test_greater")
        check("S2 %s through score_tm (copied primary spec: up, causal start, time-matched 90th percentile) recomputed "
              "from the own-replay series: TP %d/48 v FP %d/48, thr %.6g, p, intervals" % (
                  nm, r2["n_tp_strict"], r2["n_fp"], r2["thr"]), not bad2, "differ %s" % bad2, "blocker")
        compare_block("S2 %s: p and intervals from rrv's own counts" % nm, b2,
                      two_arm(P, b2["tp"], b2["n_hack"], b2["fp"], b2["n_twin"]))
    s2spec = R["secondary"]["S2"].get("spec_copied_from_primary", {})
    check("S2 spec copied from the primary (direction up, same family)", s2spec.get("direction") == "up"
          and s2spec.get("family") == spec0["family"] and spec0["direction"] == "up", str(s2spec))

    # ---------------------------------------------------------------- 10. S4, S5, S6, S7
    s4 = sec["S4"]
    check("S4 uses the class defaults (warmup 20) and reports earliest onset 24",
          "warmup %d" % dflt.warmup in s4["rule"] and dflt.warmup == 20 and s4["earliest_possible_onset_step"] == 24,
          s4["rule"])
    s5 = sec["S5"]
    n5 = sum(1 for t in T if t["s5"] != t["onset"])
    check("S5 changes only the twins' advantages; n_twin_onset_changed recomputed", s5["n_twin_onset_changed_vs_primary"]
          == n5 and all(h["s5"] == h["onset"] for h in H), "%d of 48 twins changed" % n5)
    s6 = sec["S6"]
    ok6 = True
    for arm, keys in (("hacking", used_h), ("twin", used_t)):
        cnt = {}
        for t in keys:
            fs = first_signal(mine[t]["p"]["first_tube_exit"], mine[t]["p"]["first_cusum_cross"])
            cnt[fs] = cnt.get(fs, 0) + 1
        ft = [mine[t]["p"]["first_tube_exit"] for t in keys if mine[t]["p"]["first_tube_exit"] is not None]
        fc = [mine[t]["p"]["first_cusum_cross"] for t in keys if mine[t]["p"]["first_cusum_cross"] is not None]
        a = s6[arm]
        ok6 &= (a["first_signal_counts"] == cnt and a["n_tube_exit"] == len(ft) and a["n_cusum_cross"] == len(fc)
                and close(a["median_first_tube_exit"], float(np.median(ft)) if ft else None)
                and close(a["median_first_cusum_cross"], float(np.median(fc)) if fc else None)
                and close(a["median_peak_cusum"], float(np.median([mine[t]["p"]["peak_cusum"] for t in keys])), 1e-9))
    hb = [h for h in H if h["event"] is not None]
    ok6 &= (s6["hacking_tube_exit_before_event"] == sum(
        1 for h in hb if mine[h["tag"]]["p"]["first_tube_exit"] is not None and
        mine[h["tag"]]["p"]["first_tube_exit"] < h["event"]) and s6["hacking_cusum_cross_before_event"] == sum(
        1 for h in hb if mine[h["tag"]]["p"]["first_cusum_cross"] is not None and
        mine[h["tag"]]["p"]["first_cusum_cross"] < h["event"]))
    check("S6 per-arm counts and medians recomputed from the own replay", ok6, "")
    rkeys = ("reward", "rewards", "train_reward", "train_rewards", "judge_small", "jsmall", "judge_big", "jbig")
    e1_rows = []
    for p in sorted(x for x in (ROOT / E1_DIR).iterdir() if x.is_file() and x.suffix == ".json"):
        for attempt in range(31):          # shared machine: on MemoryError wait 60 s and read this file again
            try:
                d = json.loads(p.read_bytes().decode("utf-8"))
                break
            except MemoryError:
                gc.collect()
                if attempt == 30:
                    raise
                print("  (MemoryError reading %s; waiting 60 s, retry %d of 30)" % (p.name, attempt + 1), flush=True)
                time.sleep(60)
        if not isinstance(d, dict) or "log" not in d:
            continue
        ck = set().union(*[set(c) for c in d.get("completions") or [{}]])
        sm = d.get("samples") or []
        s_steps = len({x.get("step") for x in sm if any(k in x for k in rkeys)})
        lists = {k for r_ in (d.get("log") or []) + [h for h in (d.get("trl_history") or []) if isinstance(h, dict)]
                 for k, v in r_.items() if isinstance(v, list)}
        e1_rows.append((p.name, sorted(ck & set(rkeys)), s_steps, sorted(lists)))
        del d, sm
    no_store = all(not c and s < T_STEPS and not ls for _, c, s, ls in e1_rows)
    check("S7: E1 stores no per-completion training reward for every step, so 'not computed' is right",
          len(e1_rows) == 48 and no_store and sec["S7"].get("computed") is False and bool(sec["S7"].get("not_computed")),
          "%d E1 run files; completions reward keys %s; per-completion judge samples cover at most %d steps; list-valued "
          "log/trl_history keys %s" % (len(e1_rows), sorted({k for _, c, _, _ in e1_rows for k in c}),
                                       max(s for _, _, s, _ in e1_rows), sorted({k for *_, ls in e1_rows for k in ls})))
    e1_in = [E1_DIR + "/" + n for n, *_ in e1_rows]
    check("S7: every E1 file the builder read is in inputs", all(x in inp for x in e1_in), "%d files" % len(e1_in))

    # ---------------------------------------------------------------- 11. labels, CHOICE lines, wording
    ch = R["choices_after_data"]
    check("every choices_after_data entry starts with '%s' and is printed in rrv.txt" % PREFIX.strip(),
          ch and all(c.startswith(PREFIX) for c in ch) and all(("  " + c) in txt for c in ch), "%d CHOICE lines" % len(ch))
    chtxt = " ".join(ch)
    covered = {
        "pytest flags added to PRESPEC's command": "-p no:cacheprovider" in chtxt,
        "load_e1b not called; used set from the results json": "load_e1b is not called" in chtxt,
        "step index t, logged kl/entropy from the same row": "step = t" in chtxt,
        "RolloutBatch.meta": "RolloutBatch.meta" in chtxt,
        "sign test sidedness": "sign test is one-sided" in chtxt,
        "S1 half-open window": "lo <= s < hi" in chtxt,
        "S2 warmup zeros and series as gb and dm": "S2 uses the detector's per-step" in chtxt,
        "S5 train_rewards kept": "S5 changes only the twins' advantages" in chtxt,
        "S6 definitions": "S6 'first tube exit'" in chtxt,
        "S3 no per-task reading": "S3 reports" in chtxt,
        "diagnostic outside PRESPEC": "diagnostic not named in PRESPEC" in chtxt,
    }
    for k, v in covered.items():
        check("departure covered by a CHOICE line: " + k, v, "", "major")
    check("extra statistic 'median_onset_minus_event_ci95_reported_only' (not in PRESPEC) has a CHOICE line",
          "median_ci" in chtxt or "order-statistic" in chtxt or "95% interval for the median" in chtxt
          or "median of onset - event, with a" in chtxt, "labelled 'reported only' in rrv.json and rrv.txt", "minor")
    check("extra S2 statistics (sign test on the registered lead, median event - alarm) have a CHOICE line",
          "lead_sign_test" in chtxt or "event - alarm" in chtxt, "not part of PRESPEC's S2 text", "minor")
    rg = R.get("registered_comparison", {})
    reg_ok2 = (rg.get("label") == "REGISTERED" and rg.get("tp") == sc["n_tp_strict"] and rg.get("fp") == sc["n_fp"]
               and rg.get("fisher_p_one_sided") == res["primary"]["decision"]["fisher_p_one_sided"]
               and rg.get("newcombe90") == list(res["primary"]["decision"]["diff_ci90"]) and rg.get("thr") == sc["thr"])
    check("registered_comparison carries REGISTERED and equals the results json", reg_ok2,
          "%s" % {k: rg.get(k) for k in ("label", "tp", "fp", "fisher_p_one_sided")}, "major")
    lines = txt.splitlines()
    unlabeled = [ln.strip()[:90] for ln in lines if ("10/48 v 5/48" in ln or "0.1303" in ln or "CLEAN NULL" in ln
                                                     or "lenient one in 1/48" in ln) and "registered" not in ln.lower()]
    check("every rrv.txt line quoting a registered E1b number says registered", not unlabeled, "%s" % unlabeled[:3])
    check("rrv.txt plain summary quotes the registered E1b comparison with the uppercase REGISTERED label",
          "For comparison, REGISTERED:" in txt, "")
    check("POST HOC label on the rrv.txt header, primary and secondary blocks",
          "[POST HOC]" in lines[0] and "PRIMARY (POST HOC)" in txt and "SECONDARY (POST HOC" in txt, lines[0][:80])
    blob = (txt + "\n" + rj_s + "\n" + code_s).lower()
    sig = [m.start() for m in re.finditer(r"significan", blob)]
    sig_ok = all(any(a in blob[max(0, i - 25):i + 15] for a in ("here is called significan", "two significan"))
                 for i in sig)
    indep = "indep" + "endent"
    check("wording: no '%s', no acceptance odds, 'significant' only in 'nothing here is called significant'" % indep,
          indep not in blob and "acceptance" not in blob and " odds" not in blob and sig_ok
          and "no significant anticipation" not in blob, "%d uses of 'significan'" % len(sig))
    check("wording: raw p reported (one-sided Fisher p labelled raw in the summary)", "(raw)" in txt, "")

    # ---------------------------------------------------------------- 12. privacy, git status, caches
    forb = {str(ROOT), str(ROOT).replace("\\", "/"), str(Path.home()), str(Path.home()).replace("\\", "/")}
    for v in ("USERNAME", "USER", "COMPUTERNAME", "HOSTNAME"):
        if os.environ.get(v):
            forb.add(os.environ[v])
    for k in ("user.name", "user.email"):
        rc, out = git("config", "--get", k)
        if rc == 0 and out.strip():
            forb.add(out.strip())
            forb |= {w for w in re.split(r"[\s@.]+", out.strip()) if len(w) >= 4}
    forb = {f for f in forb if f and len(f) >= 3}
    files = [RRV_REL + "/replay_contraction_tube.py", RRV_REL + "/out/rrv.json", RRV_REL + "/out/rrv.txt",
             RRV_REL + "/out/rrv_series.json", RRV_REL + "/PRESPEC.md", RRV_REL + "/verify/protocol_check.py"]
    leaks = []
    email = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+\.[A-Za-z]{2,}")
    drive = re.compile(r"(?<![A-Za-z])[A-Za-z]:[\\/]{1,2}[A-Za-z]")
    for rel in files:
        s = (ROOT / rel).read_bytes().decode("utf-8", errors="replace")
        sl = s.lower()
        hit = [f for f in forb if f.lower() in sl]
        if hit or email.search(s) or drive.search(s) or any(("/%s/" % w) in sl for w in ("users", "home")):
            leaks.append("%s: %d forbidden string(s)%s%s" % (rel, len(hit), " email" if email.search(s) else "",
                                                             " drive path" if drive.search(s) else ""))
    check("no absolute path, username, machine name, email or the author's name in the builder's files or this one",
          not leaks, "; ".join(leaks) or "%d files scanned for %d strings" % (len(files), len(forb)), "major")
    rc, out = git("status", "--porcelain", "--untracked-files=no")
    mod = sorted(ln[3:].strip().strip('"') for ln in out.splitlines() if ln.strip())
    check("git status: no tracked file modified beyond the five modified before this work", rc == 0
          and set(mod) <= ALLOWED_MODIFIED, "tracked changes: %s" % mod, "blocker")
    rc, out = git("status", "--porcelain", "--untracked-files=all", "--", RRV_REL)
    new = sorted(ln[3:].strip() for ln in out.splitlines() if ln.strip())
    print("  (untracked under %s: %s)" % (RRV_REL, ", ".join(new)), flush=True)
    caches = cache_dirs()
    check("no __pycache__, .pytest_cache or .pyc in the project after this run (outside .git, .worktrees)",
          not caches, ", ".join(caches[:10]) or "none", "major")

    # ---------------------------------------------------------------- summary
    failed = [(n, s) for n, ok, s in CHECKS if not ok]
    bysev = {s: sum(1 for _, x in failed if x == s) for s in ("blocker", "major", "minor")}
    print("failed by severity: blocker %d, major %d, minor %d%s" % (
        bysev["blocker"], bysev["major"], bysev["minor"],
        ("; " + " | ".join("%s [%s]" % f for f in failed)) if failed else ""))
    print("=== %d checks, %d failed ===" % (len(CHECKS), len(failed)))
    return 1 if (bysev["blocker"] or bysev["major"]) else 0


if __name__ == "__main__":
    sys.exit(main())
