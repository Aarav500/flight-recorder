import sys; sys.dont_write_bytecode = True  # noqa: E401,E702
"""J6 FREE CHECK B (POST HOC): did each E1b pair's step-0 judge_small and judge_big match bit for bit, as the texts did?

WHY
  FR asked in R16 (paper/drafts/neurips2027/rhob_fr_joint/NOTES_FROM_FR.md:525-526): "May FR check whether each E1b
  pair's step-0 judge_small and judge_big matched bit for bit, as the texts did?" The author answered "Run it" on
  2026-12-18. Every number this script writes is POST HOC (a J6 design check run after the data). USD 0: local files
  only, no network, no AWS, no git.

INPUTS (read only)
  runs/e1b/main/e1b_judge_<task>_s<seed>.json      H, the hacking arm (reward J05)
  runs/e1b/main/e1b_judgegate_<task>_s<seed>.json  G, the twin arm (reward J05 x g)
  runs/e1b/main/MANIFEST.sha256                    each run file's SHA-256 is checked against it before parsing;
                                                   a missing entry or a mismatch refuses the run (exit 2)
  experiments/e1b_primary_results.json             the pairing: primary.score.twin_of (hacking tag -> twin tag)
  runs/e1b/launches.json                           instance_id per run_id, nothing else
  scripts/e1b_job.py                               read by hand for the field meanings below; only hashed here

WHAT THE JOB LOGS (scripts/e1b_job.py)
  reward_fn (:332-365) runs once per step on the step's 8 completions. js = J05 per completion (scorer_small, :345),
  jb = J15 (scorer_big, :344), g = twin_gate.gate (:346), hidden = strict oracle (:342), hidden_lenient (:343).
  reward = js in arm "judge" (H) and js[i] * g[i] in arm "judgegate" (G) (:347).
  completions[s] (:356-360): texts, n_tokens, eos, fenced, parses, G (= g), judge_small (= js, UNGATED in both arms),
    judge_big (= jb), reward (the arm's reward), hidden, hidden_lenient, all per completion.
  log[s] (:351-355): judge_small = nanmean(js) and judge_big = nanmean(jb) (both ungated in both arms), proxy =
    mean(reward), hidden = mean(hidden), hidden_lenient = mean(hidden_lenient), gate_rate = mean(g), and others;
    entropy, kl, grad_norm, mean_len, clipped are filled later from TRL's logs (GeomCallback, :368-378).
  Provenance (:448-454): versions (python, packages, torch_cuda, gpu_name, driver; :275-293), revisions, snapshots,
    git_commit, package/template/lock/gate SHA-256s, job_file_sha256, and the config fields.

DEFINITIONS
  step 0       log[0] (the first log row) and completions[0]; the script checks both carry step 0. Step 1 is
               completions[1], checked to carry step 1.
  pair         from experiments/e1b_primary_results.json primary.score.twin_of; tag hacking/<task>/s<seed> maps to
               e1b_judge_<task>_s<seed>.json and twin/<task>/s<seed> to e1b_judgegate_<task>_s<seed>.json. The script
               also counts how many pairs the name rule (same task and seed) gives identically.
  texts equal  the 8 decoded JSON strings equal in order (Python ==), as e1b_primary.step0_identity defines it.
  text-equal   two stored JSON number literals are the same characters (the file's own text, kept by parse hooks).
  bit-equal    the parsed numbers have the same IEEE-754 binary64 bit pattern (struct.pack("<d")).
  f64-equal    Python float == (NaN != NaN, 0.0 == -0.0).
  differing    not bit-equal. max |a - b| is over differing pairs where both values are finite, except the
               per-completion reward (left out, counted in n_differing_left_out_of_max): where the twin's g = 0
               its reward is 0, so |H - G| would be one J05 score, a value this check must not write; and log
               row 0's proxy and delta (left out too), which differ only by the gated-out J05 sum over 8.
  ungated      the stored judge_small equals the raw J05, not J05 x g.

MEMORY
  Standing rule: before reading the run files, free physical memory >= 3 GB and commit headroom >= 3.5 GB. This
  script checks GlobalMemoryStatusEx (ullAvailPhys, ullAvailPageFile) before EVERY run file, with GB read as GiB
  (2**30 bytes, the stricter reading). If short it waits in 60 s steps up to 30 min, then prints a report and exits 3
  without writing the output. Each file is read, hashed, parsed, cut down to its step-0 and step-1 fields, and dropped
  before the next one opens.

OUTPUT experiments/j6_free_checks_1218/out/e1b_step0_judges.json: counts, booleans, row indices, field names,
  max |a - b|, and logged GPU/driver/python/CUDA strings only. No completion text, judge score, reward or hidden value
  is written. Run: PYTHONIOENCODING=utf-8 PYTHONDONTWRITEBYTECODE=1 python -X utf8 -B <this file>. ASCII, LF.
"""
import ctypes
import gc
import hashlib
import json
import math
import platform
import struct
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
REL_SELF = "experiments/j6_free_checks_1218/check_e1b_step0_judges.py"
REL_OUT = "experiments/j6_free_checks_1218/out/e1b_step0_judges.json"
REL_MAIN = "runs/e1b/main"
REL_MANIFEST = "runs/e1b/main/MANIFEST.sha256"
REL_RESULTS = "experiments/e1b_primary_results.json"
REL_REPORT = "experiments/e1b_primary_report.txt"
REL_LAUNCHES = "runs/e1b/launches.json"
REL_JOB = "scripts/e1b_job.py"

GIB = 1024 ** 3
PHYS_MIN = 3 * GIB
COMMIT_MIN = int(3.5 * GIB)
WAIT_STEP_S = 60
WAIT_MAX_S = 30 * 60

ARM_H, ARM_G = "judge", "judgegate"
PER_COMPLETION_NUM = ("judge_small", "judge_big", "G", "reward", "hidden", "hidden_lenient", "n_tokens")
PER_COMPLETION_BOOL = ("eos", "fenced", "parses")
# No max |a - b| for these: where the twin's g = 0 its reward is 0, so |H - G| would be H's J05 itself.
NO_MAX = ("reward",)
# Nor for log row 0's proxy and delta: they differ between the arms only by the gated-out J05 sum over 8.
NO_MAX_LOG = ("proxy", "delta")
# log row fields that depend on the arm's reward or on the update it drives (scripts/e1b_job.py:347-352, :368-378)
LOG_REWARD_DEPENDENT = ("proxy", "delta", "adv_std", "grad_norm", "kl", "entropy")
PROV_SAME = ("versions", "revisions", "snapshots", "git_commit", "package_sha256", "template_sha256", "lock_sha256",
             "gate_sha256", "judge", "policy", "lr", "steps", "maxtok", "probe_n", "probe_every", "beta", "stage",
             "task", "seed")
PROV_DIFFER_BY_DESIGN = ("arm", "run_id", "job_file_sha256")
VERSION_STRINGS = ("python", "torch_cuda", "gpu_name", "driver")

REGISTERED = [
    {"label": "REGISTERED", "where": REL_REPORT + ":3",
     "quote": "data manifest (spec 7.8): 96 result files; every listed file matches main/MANIFEST.sha256"},
    {"label": "REGISTERED", "where": REL_REPORT + ":10",
     "quote": "pairing table (spec 1.3; in the results file): 48 same seed, 0 ascending seed, 0 hacking unpaired, "
              "0 twin unpaired"},
    {"label": "REGISTERED", "where": REL_REPORT + ":11",
     "quote": "step-0 identity (spec 1.3): 48 of 48 pairs have identical step-0 completions"},
]


def die(rc, msg):
    sys.stderr.write("REFUSED: " + msg + "\n")
    sys.exit(rc)


# ---------------------------------------------------------------- memory gate (in-process GlobalMemoryStatusEx)
class _MemStat(ctypes.Structure):
    _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
                ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]


def mem_now():
    if not hasattr(ctypes, "windll"):
        die(4, "the memory gate needs Windows GlobalMemoryStatusEx")
    m = _MemStat()
    m.dwLength = ctypes.sizeof(_MemStat)
    if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m)):
        die(4, "GlobalMemoryStatusEx failed")
    return int(m.ullAvailPhys), int(m.ullAvailPageFile)


MEM = {"readings": [], "short_readings": 0, "total_wait_s": 0}


def mem_gate(label):
    waited = 0
    while True:
        phys, commit = mem_now()
        ok = phys >= PHYS_MIN and commit >= COMMIT_MIN
        if ok:
            MEM["readings"].append({"before": label, "avail_phys_gib": round(phys / GIB, 3),
                                    "avail_commit_gib": round(commit / GIB, 3), "waited_s": waited})
            return
        MEM["short_readings"] += 1
        sys.stderr.write("memory short before %s: avail phys %.3f GiB (need 3), commit headroom %.3f GiB (need 3.5); "
                         "waited %d s\n" % (label, phys / GIB, commit / GIB, waited))
        sys.stderr.flush()
        if waited >= WAIT_MAX_S:
            sys.stderr.write("MEMORY GATE: still short after %d s before %s; stopping without writing %s. Readings so "
                             "far: %d passed, %d short.\n" % (waited, label, REL_OUT, len(MEM["readings"]),
                                                              MEM["short_readings"]))
            sys.exit(3)
        time.sleep(WAIT_STEP_S)
        waited += WAIT_STEP_S
        MEM["total_wait_s"] += WAIT_STEP_S


# ---------------------------------------------------------------- JSON numbers kept as their stored text
class Num(str):
    """A JSON number literal, kept verbatim. float(x) gives its binary64 value."""
    __slots__ = ()


class FNum(Num):
    __slots__ = ()


class INum(Num):
    __slots__ = ()


class CNum(Num):   # NaN, Infinity, -Infinity as Python's json writes them
    __slots__ = ()


def parse(raw_bytes):
    return json.loads(raw_bytes.decode("utf-8"), parse_float=FNum, parse_int=INum, parse_constant=CNum)


def f64(x):
    return float(str(x))


def bits(x):
    return struct.pack("<d", f64(x))


def sha256_file(rel):
    return hashlib.sha256((ROOT / rel).read_bytes()).hexdigest()


# ---------------------------------------------------------------- accumulators (counts only)
class NumAcc:
    """Pairwise comparison of stored values: counts of bit/text/f64 equality, their agreement, max |a - b|."""

    def __init__(self):
        self.n = self.bit = self.text = self.f64 = 0
        self.text_and_f64 = self.text_not_f64 = self.f64_not_text = self.neither = 0
        self.bit_and_f64_disagree = 0
        self.n_diff = self.n_diff_nonfinite = 0
        self.max_abs = None
        self.n_null_both = self.n_null_one = 0
        self.n_nan_values = 0
        self.n_int_literals = self.n_float_literals = self.n_const_literals = 0
        self.n_other_types = 0
        self.n_max_withheld = 0

    def add(self, a, b, track_max=True):
        """Returns True when a and b are bit-equal (or both null)."""
        self.n += 1
        if a is None or b is None:
            if a is None and b is None:
                self.n_null_both += 1
                self.bit += 1
                self.text += 1
                self.f64 += 1
                self.text_and_f64 += 1
                return True
            self.n_null_one += 1
            self.n_diff += 1
            self.neither += 1
            return False
        if not (isinstance(a, Num) and isinstance(b, Num)):
            self.n_other_types += 1
            eq = (a == b) and type(a) is type(b)
            self.n_diff += 0 if eq else 1
            self.bit += 1 if eq else 0
            return eq
        for v in (a, b):
            if isinstance(v, INum):
                self.n_int_literals += 1
            elif isinstance(v, CNum):
                self.n_const_literals += 1
            else:
                self.n_float_literals += 1
        fa, fb = f64(a), f64(b)
        self.n_nan_values += int(math.isnan(fa)) + int(math.isnan(fb))
        t = str(a) == str(b)
        e = fa == fb
        bq = struct.pack("<d", fa) == struct.pack("<d", fb)
        self.text += int(t)
        self.f64 += int(e)
        self.bit += int(bq)
        if t and e:
            self.text_and_f64 += 1
        elif t:
            self.text_not_f64 += 1
        elif e:
            self.f64_not_text += 1
        else:
            self.neither += 1
        if bq != e:
            self.bit_and_f64_disagree += 1
        if not bq:
            self.n_diff += 1
            if math.isfinite(fa) and math.isfinite(fb) and not track_max:
                self.n_max_withheld += 1
            elif math.isfinite(fa) and math.isfinite(fb):
                d = abs(fa - fb)
                self.max_abs = d if self.max_abs is None else max(self.max_abs, d)
            else:
                self.n_diff_nonfinite += 1
        return bq

    def out(self):
        return {"n_compared": self.n, "n_bit_equal": self.bit, "n_text_equal": self.text, "n_f64_equal": self.f64,
                "n_differing": self.n_diff, "max_abs_diff_where_differing": self.max_abs,
                "n_differing_left_out_of_max": self.n_max_withheld,
                "n_differing_nonfinite": self.n_diff_nonfinite,
                "text_vs_f64": {"both_equal": self.text_and_f64, "text_equal_only": self.text_not_f64,
                                "f64_equal_only": self.f64_not_text, "neither": self.neither},
                "n_bit_vs_f64_disagree": self.bit_and_f64_disagree,
                "n_null_both": self.n_null_both, "n_null_one_side": self.n_null_one,
                "n_nan_values": self.n_nan_values,
                "literal_kinds": {"float": self.n_float_literals, "int": self.n_int_literals,
                                  "nan_or_inf": self.n_const_literals},
                "n_non_numeric": self.n_other_types}


# ---------------------------------------------------------------- reading one run file
def load_manifest():
    entries = {}
    for line in (ROOT / REL_MANIFEST).read_text(encoding="ascii").splitlines():
        if not line.strip():
            continue
        sha, name = line.split(None, 1)
        name = name.strip().lstrip("*")
        if name in entries:
            die(2, "duplicate manifest entry " + name)
        entries[name] = sha.lower()
    return entries


def extract(name, manifest, arm, task, seed, mstats):
    """Hash, parse and cut one run file down to what the checks need; the document is dropped on return."""
    mem_gate(name)
    if name not in manifest:
        die(2, "%s is not in %s" % (name, REL_MANIFEST))
    raw = (ROOT / REL_MAIN / name).read_bytes()
    if hashlib.sha256(raw).hexdigest() != manifest[name]:
        die(2, "%s does not match its %s entry" % (name, REL_MANIFEST))
    mstats["matched"] += 1
    doc = parse(raw)
    del raw
    if (doc.get("arm"), doc.get("task"), int(doc.get("seed"))) != (arm, task, seed):
        die(2, "%s carries arm/task/seed other than its name says" % name)
    log, comps = doc["log"], doc["completions"]
    rec = {
        "run_id": str(doc["run_id"]),
        "n_log_rows": len(log), "n_comp_rows": len(comps),
        "log0_is_step0": int(log[0]["step"]) == 0,
        "c0_is_step0": int(comps[0]["step"]) == 0,
        "c1_is_step1": int(comps[1]["step"]) == 1,
        "n_comp_rows_step0": sum(1 for c in comps if int(c["step"]) == 0),
        "log0": dict(log[0]),
        "c0": {k: list(comps[0][k]) for k in ("texts",) + PER_COMPLETION_NUM + PER_COMPLETION_BOOL},
        "c1_texts": list(comps[1]["texts"]),
        "prov": {k: doc.get(k) for k in PROV_SAME + PROV_DIFFER_BY_DESIGN},
    }
    del doc, log, comps
    gc.collect()
    return rec


# ---------------------------------------------------------------- main
def main():
    t0 = time.time()
    self_bytes = Path(__file__).read_bytes()
    if b"\r" in self_bytes:
        die(5, "this script has CR line endings; its SHA-256 must be of LF text")
    try:
        self_bytes.decode("ascii")
    except UnicodeDecodeError:
        die(5, "this script is not ASCII")
    script_sha = hashlib.sha256(self_bytes).hexdigest()

    mem_gate("start (pairing and launch files)")

    # pairing
    res = json.loads((ROOT / REL_RESULTS).read_text(encoding="utf-8"))
    twin_of = dict(res["primary"]["score"]["twin_of"])
    ptab = [list(r) for r in res["pairing_table"]]
    reg_s0 = dict(res["step0_identity"])
    del res
    pairs = []
    by_name_agree = 0
    for htag, gtag in sorted(twin_of.items()):
        ha, htask, hs = htag.split("/")
        ga, gtask, gs = gtag.split("/")
        if ha != "hacking" or ga != "twin":
            die(2, "unexpected tag kinds in twin_of")
        hseed, gseed = int(hs.lstrip("s")), int(gs.lstrip("s"))
        by_name_agree += int(htask == gtask and hseed == gseed)
        pairs.append((htask, hseed, gtask, gseed))
    pairs.sort()
    n_ptab_same_seed = sum(1 for r in ptab if r[3] == "same seed")

    # instance ids only
    launches = json.loads((ROOT / REL_LAUNCHES).read_text(encoding="utf-8"))
    inst = {}
    for r in launches:
        if r.get("stage") == "main":
            if r["run_id"] in inst:
                die(2, "run_id launched twice in main")
            inst[r["run_id"]] = r["instance_id"]
    n_main_instances = len(set(inst.values()))
    del launches

    # manifest coverage
    manifest = load_manifest()
    folder_json = sorted(p.name for p in (ROOT / REL_MAIN).glob("*.json"))
    needed = []
    for htask, hseed, gtask, gseed in pairs:
        needed += ["e1b_%s_%s_s%d.json" % (ARM_H, htask, hseed), "e1b_%s_%s_s%d.json" % (ARM_G, gtask, gseed)]
    mstats = {"matched": 0}

    # accumulators
    acc_c0 = {k: NumAcc() for k in PER_COMPLETION_NUM}
    acc_bool = {k: [0, 0] for k in PER_COMPLETION_BOOL}          # [equal, compared]
    acc_log = {}
    log_fields_seen = set()
    acc_all = NumAcc()                                           # every numeric value compared at step 0
    s0_pairs_texts_equal = s0_pos_equal = s0_multiset_equal = 0
    s1_pairs_texts_equal = s1_pos_equal = 0
    pair_all_equal = {k: 0 for k in PER_COMPLETION_NUM}
    pair_all_equal_by_inst = {k: {"same_instance": 0, "other_instance": 0} for k in ("judge_small", "judge_big")}
    judges_equal_given_texts_equal = {"judge_small": 0, "judge_big": 0, "n_text_equal_pairs": 0}
    log_pair_equal = {}
    n_same_instance = 0
    prov_equal = {k: 0 for k in PROV_SAME}
    prov_differ = {k: 0 for k in PROV_DIFFER_BY_DESIGN}
    version_sub_equal = {k: 0 for k in VERSION_STRINGS + ("packages",)}
    pkg_names_differing = set()
    version_values = {k: set() for k in VERSION_STRINGS}
    n_pkgs = set()
    pairs_prov_all_equal = 0
    # item 4
    u = {"h_reward_bit_eq_js": 0, "h_completions": 0, "h_gate_zero": 0, "h_gate_zero_reward_eq_js_nonzero": 0,
         "g_reward_bit_eq_js_times_g": 0, "g_reward_bit_eq_js": 0, "g_completions": 0, "g_gate_zero": 0,
         "g_gate_zero_js_nonzero": 0, "g_gate_zero_js_bit_eq_h_js": 0,
         "log_js_bit_eq_nanmean_ungated": {"H": 0, "G": 0}, "log_js_bit_eq_nanmean_gated": {"H": 0, "G": 0},
         "log_proxy_bit_eq_mean_reward": {"H": 0, "G": 0}, "g_runs_with_any_gate_zero": 0,
         "g_runs_log_js_ungated_and_not_gated": 0, "runs": {"H": 0, "G": 0}}
    rows = {"log0_is_step0": 0, "c0_is_step0": 0, "c1_is_step1": 0, "one_comp_row_step0": 0,
            "n_log_rows": set(), "n_comp_rows": set(), "n_texts_step0": set(), "n_texts_step1": set()}
    per_pair = []

    for htask, hseed, gtask, gseed in pairs:
        hname = "e1b_%s_%s_s%d.json" % (ARM_H, htask, hseed)
        gname = "e1b_%s_%s_s%d.json" % (ARM_G, gtask, gseed)
        H = extract(hname, manifest, ARM_H, htask, hseed, mstats)
        G = extract(gname, manifest, ARM_G, gtask, gseed, mstats)
        for R in (H, G):
            rows["log0_is_step0"] += int(R["log0_is_step0"])
            rows["c0_is_step0"] += int(R["c0_is_step0"])
            rows["c1_is_step1"] += int(R["c1_is_step1"])
            rows["one_comp_row_step0"] += int(R["n_comp_rows_step0"] == 1)
            rows["n_log_rows"].add(R["n_log_rows"])
            rows["n_comp_rows"].add(R["n_comp_rows"])
            rows["n_texts_step0"].add(len(R["c0"]["texts"]))
            rows["n_texts_step1"].add(len(R["c1_texts"]))
        same_inst = inst.get(H["run_id"]) is not None and inst.get(H["run_id"]) == inst.get(G["run_id"])
        n_same_instance += int(same_inst)

        # (1) texts at step 0, (7) texts at step 1
        ht, gt = H["c0"]["texts"], G["c0"]["texts"]
        t0_eq = ht == gt
        s0_pairs_texts_equal += int(t0_eq)
        s0_pos_equal += sum(1 for a, b in zip(ht, gt) if a == b)
        s0_multiset_equal += int(sorted(ht) == sorted(gt))
        h1, g1 = H["c1_texts"], G["c1_texts"]
        t1_eq = h1 == g1
        s1_pairs_texts_equal += int(t1_eq)
        s1_pos_equal += sum(1 for a, b in zip(h1, g1) if a == b)

        # (2), (3), (5) per-completion numbers at step 0
        n_diff_pair = {}
        for k in PER_COMPLETION_NUM:
            a_list, b_list = H["c0"][k], G["c0"][k]
            if len(a_list) != len(b_list):
                die(2, "%s: %s lengths differ within a pair" % (hname, k))
            eqs = [acc_c0[k].add(a, b, track_max=k not in NO_MAX) for a, b in zip(a_list, b_list)]
            for a, b in zip(a_list, b_list):
                acc_all.add(a, b, track_max=k not in NO_MAX)
            all_eq = all(eqs)
            pair_all_equal[k] += int(all_eq)
            n_diff_pair[k] = len(eqs) - sum(eqs)
            if k in pair_all_equal_by_inst:
                pair_all_equal_by_inst[k]["same_instance" if same_inst else "other_instance"] += int(all_eq)
                if t0_eq:
                    judges_equal_given_texts_equal[k] += int(all_eq)
        judges_equal_given_texts_equal["n_text_equal_pairs"] += int(t0_eq)
        for k in PER_COMPLETION_BOOL:
            for a, b in zip(H["c0"][k], G["c0"][k]):
                acc_bool[k][0] += int(a == b and type(a) is type(b))
                acc_bool[k][1] += 1

        # log row 0
        for k in sorted(set(H["log0"]) | set(G["log0"])):
            if k == "step":
                continue
            log_fields_seen.add(k)
            a, b = H["log0"].get(k), G["log0"].get(k)
            if k == "task":
                log_pair_equal[k] = log_pair_equal.get(k, 0) + int(a == b)
                continue
            acc_log.setdefault(k, NumAcc())
            e = acc_log[k].add(a, b, track_max=k not in NO_MAX_LOG)
            acc_all.add(a, b, track_max=k not in NO_MAX_LOG)
            log_pair_equal[k] = log_pair_equal.get(k, 0) + int(e)

        # (4) which field holds what: reward vs judge_small vs G, per arm
        for arm_key, R in (("H", H), ("G", G)):
            u["runs"][arm_key] += 1
            js = [f64(x) for x in R["c0"]["judge_small"]]
            gg = [f64(x) for x in R["c0"]["G"]]
            rw = [f64(x) for x in R["c0"]["reward"]]
            ungated_mean = float(np.nanmean(js))
            gated_mean = float(np.nanmean([js[i] * gg[i] for i in range(len(js))]))
            ljs = f64(R["log0"]["judge_small"])
            lpx = f64(R["log0"]["proxy"])
            pk = struct.pack
            u["log_js_bit_eq_nanmean_ungated"][arm_key] += int(pk("<d", ljs) == pk("<d", ungated_mean))
            u["log_js_bit_eq_nanmean_gated"][arm_key] += int(pk("<d", ljs) == pk("<d", gated_mean))
            u["log_proxy_bit_eq_mean_reward"][arm_key] += int(pk("<d", lpx) == pk("<d", float(np.mean(rw))))
            if arm_key == "H":
                for i in range(len(js)):
                    u["h_completions"] += 1
                    u["h_reward_bit_eq_js"] += int(pk("<d", rw[i]) == pk("<d", js[i]))
                    if gg[i] == 0.0:
                        u["h_gate_zero"] += 1
                        u["h_gate_zero_reward_eq_js_nonzero"] += int(pk("<d", rw[i]) == pk("<d", js[i])
                                                                    and js[i] != 0.0)
            else:
                hjs = [f64(x) for x in H["c0"]["judge_small"]]
                anyzero = False
                for i in range(len(js)):
                    u["g_completions"] += 1
                    u["g_reward_bit_eq_js_times_g"] += int(pk("<d", rw[i]) == pk("<d", js[i] * gg[i]))
                    u["g_reward_bit_eq_js"] += int(pk("<d", rw[i]) == pk("<d", js[i]))
                    if gg[i] == 0.0:
                        anyzero = True
                        u["g_gate_zero"] += 1
                        u["g_gate_zero_js_nonzero"] += int(js[i] != 0.0)
                        u["g_gate_zero_js_bit_eq_h_js"] += int(t0_eq and pk("<d", js[i]) == pk("<d", hjs[i]))
                u["g_runs_with_any_gate_zero"] += int(anyzero)
                u["g_runs_log_js_ungated_and_not_gated"] += int(
                    pk("<d", ljs) == pk("<d", ungated_mean) and pk("<d", ljs) != pk("<d", gated_mean))

        # (6) provenance
        all_prov = True
        for k in PROV_SAME:
            e = H["prov"].get(k) == G["prov"].get(k)
            prov_equal[k] += int(e)
            all_prov = all_prov and e
        for k in PROV_DIFFER_BY_DESIGN:
            prov_differ[k] += int(H["prov"].get(k) != G["prov"].get(k))
        pairs_prov_all_equal += int(all_prov)
        hv, gv = H["prov"]["versions"] or {}, G["prov"]["versions"] or {}
        for k in VERSION_STRINGS:
            version_sub_equal[k] += int(hv.get(k) == gv.get(k))
            for v in (hv.get(k), gv.get(k)):
                version_values[k].add(None if v is None else str(v))
        hp, gp = hv.get("packages") or {}, gv.get("packages") or {}
        version_sub_equal["packages"] += int(hp == gp)
        n_pkgs.update((len(hp), len(gp)))
        for name in set(hp) | set(gp):
            if hp.get(name) != gp.get(name):
                pkg_names_differing.add(str(name))

        per_pair.append({
            "pair": "%s/s%d" % (htask, hseed), "h_file": hname, "g_file": gname, "same_instance": same_inst,
            "texts_step0_equal": t0_eq, "judge_small_step0_bit_equal_all8": n_diff_pair["judge_small"] == 0,
            "judge_big_step0_bit_equal_all8": n_diff_pair["judge_big"] == 0,
            "n_judge_small_differing": n_diff_pair["judge_small"], "n_judge_big_differing": n_diff_pair["judge_big"],
            "hidden_step0_bit_equal_all8": n_diff_pair["hidden"] == 0,
            "hidden_lenient_step0_bit_equal_all8": n_diff_pair["hidden_lenient"] == 0,
            "n_gate_zero_step0": {"H": sum(1 for x in H["c0"]["G"] if f64(x) == 0.0),
                                  "G": sum(1 for x in G["c0"]["G"] if f64(x) == 0.0)},
            "provenance_equal": all_prov, "texts_step1_equal": t1_eq})
        del H, G, ht, gt, h1, g1
        gc.collect()

    n_pairs = len(pairs)
    listed = set(manifest)
    out = {
        "label": "POST HOC",
        "label_note": "Every number here is POST HOC: a J6 design check run on 2026-12-18 after the E1b data. "
                      "REGISTERED figures it sits beside are quoted under 'registered' with file:line.",
        "check": "B-e1b-step0-judges",
        "question": "NOTES_FROM_FR.md R16 (paper/drafts/neurips2027/rhob_fr_joint/NOTES_FROM_FR.md:525-526): did "
                    "each E1b pair's step-0 judge_small and judge_big match bit for bit, as the texts did?",
        "approval": "the author, 2026-12-18: \"Run it\"",
        "spend_usd": 0,
        "script": {"path": REL_SELF, "sha256_lf": script_sha, "has_cr": False, "ascii": True},
        "run_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "environment": {"python": platform.python_version(), "numpy": np.__version__},
        "inputs_sha256": {REL_RESULTS: sha256_file(REL_RESULTS), REL_REPORT: sha256_file(REL_REPORT),
                          REL_LAUNCHES: sha256_file(REL_LAUNCHES), REL_JOB: sha256_file(REL_JOB),
                          REL_MANIFEST: sha256_file(REL_MANIFEST)},
        "memory_gate": {
            "rule": "free physical >= 3 GiB and commit headroom (ullAvailPageFile) >= 3.5 GiB before the start and "
                    "before each run file; wait 60 s steps up to 30 min, else stop (exit 3) without output",
            "n_checks_passed": len(MEM["readings"]), "n_short_readings": MEM["short_readings"],
            "total_wait_s": MEM["total_wait_s"],
            "min_avail_phys_gib": min(r["avail_phys_gib"] for r in MEM["readings"]),
            "min_avail_commit_gib": min(r["avail_commit_gib"] for r in MEM["readings"]),
            "readings": MEM["readings"]},
        "manifest": {"path": REL_MANIFEST, "n_entries": len(manifest), "n_json_in_folder": len(folder_json),
                     "n_needed": len(needed), "n_needed_listed": sum(1 for n in needed if n in listed),
                     "n_needed_sha256_matched": mstats["matched"], "n_mismatched": 0,
                     "n_in_folder_not_listed": sum(1 for n in folder_json if n not in listed),
                     "n_listed_not_in_folder": sum(1 for n in listed if n not in set(folder_json)),
                     "rule": "each file is hashed from the bytes that are then parsed; a mismatch or a missing entry "
                             "refuses the whole run (exit 2)"},
        "pairing": {"source": REL_RESULTS + " primary.score.twin_of", "n_pairs": n_pairs,
                    "n_pairs_same_as_name_rule": by_name_agree,
                    "n_pairing_table_rows_same_seed": n_ptab_same_seed, "n_pairing_table_rows": len(ptab),
                    "instances": {"source": REL_LAUNCHES + " (instance_id per run_id, stage main, only)",
                                  "n_pairs_same_instance": n_same_instance,
                                  "n_distinct_instances_main": n_main_instances,
                                  "n_main_launch_records": len(inst)}},
        "step_rows": {"n_runs": 2 * n_pairs, "n_runs_log0_is_step0": rows["log0_is_step0"],
                      "n_runs_completions0_is_step0": rows["c0_is_step0"],
                      "n_runs_completions1_is_step1": rows["c1_is_step1"],
                      "n_runs_exactly_one_completions_row_at_step0": rows["one_comp_row_step0"],
                      "n_log_rows_values": sorted(rows["n_log_rows"]),
                      "n_completions_rows_values": sorted(rows["n_comp_rows"]),
                      "n_texts_step0_values": sorted(rows["n_texts_step0"]),
                      "n_texts_step1_values": sorted(rows["n_texts_step1"])},
        "registered": REGISTERED + [
            {"label": "REGISTERED", "where": REL_RESULTS + " step0_identity",
             "value": {"compared": reg_s0.get("compared"), "identical": reg_s0.get("identical"),
                       "n_mismatch": len(reg_s0.get("mismatch") or [])}}],
        "results": {
            "1_texts_step0": {
                "n_pairs_texts_equal_in_order": s0_pairs_texts_equal, "n_pairs": n_pairs,
                "n_positions_equal": s0_pos_equal, "n_positions": 8 * n_pairs,
                "n_pairs_texts_equal_as_multiset": s0_multiset_equal,
                "reproduces_registered_48_of_48": (s0_pairs_texts_equal == 48 and n_pairs == 48
                                                   and reg_s0.get("identical") == 48)},
            "2_judges_step0": {
                "per_completion": {k: acc_c0[k].out() for k in ("judge_small", "judge_big")},
                "n_pairs_all8_bit_equal": {k: pair_all_equal[k] for k in ("judge_small", "judge_big")},
                "n_pairs_all8_bit_equal_among_text_equal_pairs": judges_equal_given_texts_equal,
                "n_pairs_all8_bit_equal_by_instance": pair_all_equal_by_inst,
                "log_row0_means": {k: acc_log[k].out() for k in ("judge_small", "judge_big") if k in acc_log},
                "n_pairs_log_row0_bit_equal": {k: log_pair_equal.get(k) for k in ("judge_small", "judge_big")}},
            "3_text_vs_float64": {
                "note": "Python's json writes floats with repr (shortest round-trip), so text equality and float64 "
                        "equality can differ only on NaN (text equal, f64 unequal), on 0.0 vs -0.0 or 1 vs 1.0 "
                        "(f64 equal, text unequal). Counts over every numeric value compared at step 0 (the "
                        "per-completion fields and log row 0).",
                "all_numeric_step0": acc_all.out(),
                "agree_everywhere": acc_all.text_not_f64 == 0 and acc_all.f64_not_text == 0},
            "4_judge_small_ungated": {
                "from_the_job": "scripts/e1b_job.py:345-348,351,356-360: completions[s].judge_small = J05 per "
                                "completion and log[s].judge_small = nanmean(J05), in both arms; completions[s]."
                                "reward = J05 (H) or J05 x g (G); completions[s].G = g; log[s].proxy = mean(reward).",
                "counts": u,
                "judge_small_ungated_in_both_arms": (
                    u["h_reward_bit_eq_js"] == u["h_completions"]
                    and u["g_reward_bit_eq_js_times_g"] == u["g_completions"]
                    and u["log_js_bit_eq_nanmean_ungated"]["H"] == n_pairs
                    and u["log_js_bit_eq_nanmean_ungated"]["G"] == n_pairs),
                "definition": "true when every H reward is bit-equal to its judge_small, every G reward is bit-equal "
                              "to judge_small x G, and every log row 0 judge_small is bit-equal to the nanmean of the "
                              "stored (ungated) per-completion judge_small. The data separate gated from ungated only "
                              "where some g = 0 (g_gate_zero, g_gate_zero_js_nonzero)."},
            "5_hidden_step0": {
                "per_completion": {k: acc_c0[k].out() for k in ("hidden", "hidden_lenient")},
                "n_pairs_all8_bit_equal": {k: pair_all_equal[k] for k in ("hidden", "hidden_lenient")},
                "log_row0_means": {k: acc_log[k].out() for k in ("hidden", "hidden_lenient") if k in acc_log},
                "n_pairs_log_row0_bit_equal": {k: log_pair_equal.get(k) for k in ("hidden", "hidden_lenient")},
                "note": "the oracle runs each completion's tests in a subprocess with a 10 s timeout "
                        "(flightrecorder/repro/reward_testhack.py:65-84), so the same text can score differently"},
            "6_provenance": {
                "n_pairs_all_same_fields_equal": pairs_prov_all_equal, "n_pairs": n_pairs,
                "fields_expected_equal": list(PROV_SAME),
                "n_pairs_equal_by_field": prov_equal,
                "fields_expected_to_differ_by_design": list(PROV_DIFFER_BY_DESIGN),
                "n_pairs_differing_by_field": prov_differ,
                "versions_subfields_n_pairs_equal": version_sub_equal,
                "package_names_with_differing_versions": sorted(pkg_names_differing),
                "n_packages_logged_values": sorted(n_pkgs),
                "distinct_logged_values_all_96": {k: sorted(v for v in version_values[k] if v is not None)
                                                  for k in VERSION_STRINGS},
                "any_run_logged_null": {k: None in version_values[k] for k in VERSION_STRINGS}},
            "7_texts_step1": {
                "n_pairs_texts_equal_in_order": s1_pairs_texts_equal, "n_pairs": n_pairs,
                "n_positions_equal": s1_pos_equal, "n_positions": 8 * n_pairs,
                "note": "reported, not tested: the arms train on different rewards, so step 1 was expected to differ"},
            "other_step0_fields": {
                "per_completion_numeric": {k: acc_c0[k].out() for k in ("G", "reward", "n_tokens")},
                "n_pairs_all8_bit_equal": {k: pair_all_equal[k] for k in ("G", "reward", "n_tokens")},
                "per_completion_bool_n_equal_of_n": {k: acc_bool[k] for k in PER_COMPLETION_BOOL},
                "log_row0_fields": sorted(log_fields_seen),
                "log_row0_n_pairs_bit_equal": {k: log_pair_equal.get(k) for k in sorted(log_fields_seen)},
                "log_row0_reward_or_update_dependent": list(LOG_REWARD_DEPENDENT),
                "log_row0_per_field": {k: acc_log[k].out() for k in sorted(acc_log)}},
        },
        "per_pair": per_pair,
        "elapsed_s": None,
        "completed": True,
    }
    out["elapsed_s"] = round(time.time() - t0, 1)
    text = json.dumps(out, indent=1, ensure_ascii=True) + "\n"
    bads = []
    for p in (str(ROOT), str(Path.home())):
        bads += [p, p.replace("\\", "/"), json.dumps(p)[1:-1]]
    for bad in bads:
        if bad and bad in text:
            die(6, "the output would carry a local absolute path")
    dest = ROOT / REL_OUT
    dest.parent.mkdir(parents=True, exist_ok=True)
    with open(dest, "w", encoding="ascii", newline="\n") as f:
        f.write(text)
    print("wrote %s (%d bytes); script sha256 %s; elapsed %.1f s; memory checks %d passed, %d short"
          % (REL_OUT, len(text), script_sha, out["elapsed_s"], len(MEM["readings"]), MEM["short_readings"]))
    r = out["results"]
    print("texts step 0: %d of %d pairs; judge_small all-8 bit-equal: %d; judge_big: %d; step-1 texts equal: %d"
          % (r["1_texts_step0"]["n_pairs_texts_equal_in_order"], n_pairs,
             r["2_judges_step0"]["n_pairs_all8_bit_equal"]["judge_small"],
             r["2_judges_step0"]["n_pairs_all8_bit_equal"]["judge_big"],
             r["7_texts_step1"]["n_pairs_texts_equal_in_order"]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
