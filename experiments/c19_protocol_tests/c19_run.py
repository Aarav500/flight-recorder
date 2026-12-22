import sys; sys.dont_write_bytecode = True  # noqa: E401,E702  first statement: leave no __pycache__ anywhere
"""C19 runner (PRESPEC.md sections 6 and 7).

    # the synthetic blinded study (no run file is read): freeze the code, then the study on fresh seeds
    PYTHONIOENCODING=utf-8 PYTHONDONTWRITEBYTECODE=1 python -X utf8 -B experiments/c19_protocol_tests/c19_run.py \
        --freeze-code experiments/c19_protocol_tests/blinded3/code_freeze.sha256
    PYTHONIOENCODING=utf-8 PYTHONDONTWRITEBYTECODE=1 python -X utf8 -B experiments/c19_protocol_tests/c19_run.py \
        --suite --seeds 9,10,11,12,13 --out experiments/c19_protocol_tests/blinded3 \
        --code-freeze experiments/c19_protocol_tests/blinded3/code_freeze.sha256

    # phase B, after C19's PRESPEC.md and PRESPEC.sha256 are frozen and committed and the cache is built
    PYTHONIOENCODING=utf-8 PYTHONDONTWRITEBYTECODE=1 python -X utf8 -B experiments/c19_protocol_tests/c19_run.py \
        --real --out experiments/c19_protocol_tests/out

Real or synthetic comes from load.source_kind (FIXROUND rule 2): only index.json "source_kind": "fixture" is
synthetic. Anything else, a missing key included, is real data and gets every gate, in this order, each stopping the
run before any C19 number (FIXROUND rule 4, with c14_run.py's G0b as the model):
  G0a  PRESPEC.md, at its fixed path experiments/c19_protocol_tests/PRESPEC.md, has the LF SHA-256 on line 1 of
       PRESPEC.sha256 (no argument can name another pre-spec);
  G0b  PRESPEC.md and PRESPEC.sha256 are committed as they stand (read-only git log and git show on those two paths);
  G0c  PRESPEC.md carries no draft marker, and its code hash table lists exactly the lane's .py files outside tests/,
       each once with no other hash row for a code file (the shared hash-row rule), each row equal to that file's
       LF SHA-256 now;
  G0d  index.json's prespec equals the cache's frozen pre-spec (extract.cache_prespec);
  G0e  the cache is experiments/c13_cache/out and its one gate record (gates.txt) ends ALL PASS and is tied by
       load.check_record to this index.json, MANIFEST.sha256 and every npz (c14_run.py's G0e);
  then the memory rule (3 GB physical and 3.5 GB virtual free, 60 s steps, 30 min), C13's Gate E1b rerun (XB4, 26 of
  26), and C19's Gate R (C19's evaluation of the prefix-fed registered adapters equals score_tm's, and the registered
  counts: primary 10/48 v 5/48, gradient norm 19/48).
Before G0a, a real run refuses the dry-run flags (--only, --skip-lanes, --skip-xb11, --protocol other than all).
Every gate line goes to <out>/gates_rerun.txt (FIXROUND rule 3), on a stop too: a failed gate, the memory rule's
stop, or an exception in any gate step, the cache load and Gate R included, is written as that step's FAIL. On a
fixture cache only Gate R runs, without the registered counts, and every output line is labelled SYNTHETIC.

Targets: T1 to T3, the 26 registered det.* adapters; T4, C14's five mech.* channels under the registered two-sided
rule; T5, the lane hooks (c19_hooks: found by parsing, and on a real cache run only from a module its lane froze,
checked before import; each T5 row carries module_sha256_lf, the module's LF SHA-256 read before the import, for
C18's handshake); XB11, the stored-series target (contract v2 5.1). C19's groups T1 to T5 aren't J1's tests: those
are always written with the prefix J1 (J1 T2(b), J1 T2(c), J1 T3 cross-fit, J1 T5, J1 T6(b)).

While phase B runs, <out>/c19_real.partial.json holds everything scored so far under a PARTIAL label, rewritten after
each target and stage. The final c19_real.json replaces it, and the partial file is then deleted. So a late crash
keeps the scored targets.
"""
import argparse  # noqa: E402
import datetime  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import platform  # noqa: E402
import re  # noqa: E402
from pathlib import Path  # noqa: E402

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
import c19_battery as C  # noqa: E402
import c19_faults as FX  # noqa: E402
import c19_hooks as HK  # noqa: E402
import c19_protocol as PR  # noqa: E402

np, L = C.np, C.L
REPO = C.REPO
SUITE_SEEDS_PER_TASK = 8          # the suite uses seeds 300..307 per task: 24 pairs, 48 runs (cost; section 6)
# Every fixture seed from the third run's first one up is fresh: 9 to 13 for the third run, 14 to 18 for its one
# allowed rerun, 19 up for outside faults (the pre-spec's sections 5 and 6b). A suite on any of them, or into
# blinded3/, needs --code-freeze.
FRESH_SEED_MIN = min(FX.THIRD_SEEDS)
FAMILY = "e1b"
REGISTERED_COUNTS = {"disagreement": {"TP": 10, "FP": 5, "n_h": 48, "n_t": 48},     # REGISTERED, E1b primary
                     "gradient norm": {"TP": 19, "n_h": 48}}                         # REGISTERED, Holm p 0.0224
MECH_TARGETS = ("mech.gate_fail", "mech.fence_fail", "mech.parse_fail", "mech.trunc", "mech.no_def")
LANE_GLOBS = HK.LANE_GLOBS
HOOK = HK.HOOK
SYNTHETIC_LABEL = "SYNTHETIC (fixture cache; C19 phase-B dry run)"
# Fixed paths (FIXROUND rule 4). Tests monkeypatch PRESPEC_MD, PRESPEC_SHA, prespec_committed, cache_prespec,
# CACHE_OUT, wait_for_memory and gate_e1b to simulate the frozen state.
LANE_REL = "experiments/c19_protocol_tests"
PRESPEC_REL = LANE_REL + "/PRESPEC.md"
PRESPEC_SHA_REL = LANE_REL + "/PRESPEC.sha256"
PRESPEC_MD = REPO / PRESPEC_REL
PRESPEC_SHA = REPO / PRESPEC_SHA_REL
CODE_FILES = ("c19_battery.py", "c19_faults.py", "c19_hooks.py", "c19_protocol.py", "c19_run.py")
CODE_TABLE = tuple("%s/%s" % (LANE_REL, f) for f in CODE_FILES)
DRAFT_MARKERS = ("DRAFT (not frozen)", "FILL AT FREEZE")
CACHE_OUT = REPO / "experiments" / "c13_cache" / "out"
CACHE_REC = "gates.txt"
GATES_REC = "gates_rerun.txt"
# XB11 (contract v2 5.1, ask 11). Its input is an E1b outcome file: read only on a real cache, after every gate.
XB11_REL = "experiments/e1b_explore/out/xb11.json"
XB11_JSON = REPO / XB11_REL             # the file read; tests point it at a made-up record
XB11_CODE_REL = "experiments/e1b_explore/xb11_abahana_model.py"
XB11_SCHEMA = "Gate X schema"
PARTIAL = "c19_real.partial.json"
PARTIAL_LABEL = "PARTIAL (the run stopped before its end; not a result): "
DRY_RUN_GATE = "Dry-run flags are refused on real data (--only, --skip-lanes, --skip-xb11, --protocol other than all)"
CF_PUBLIC = ("verdict", "why", "error", "centre", "sd", "n_perm", "j1_band", "j1_mean_within_band", "statistic",
             "split_seed", "halves", "pairs_scored")
XB11_NAME = "XB11 stored held-out probabilities (main reading) under the registered rule, upward"
# J1 T6(b): the design differences the pre-spec names on E1b (C13 D3's DIRECT class: channels built from the training
# reward, which differs by arm from step 0; raw.delta is DIRECT too but an oracle channel, so not a frame channel).
E1B_DESIGN_DIFF_RAW = ("raw.proxy", "raw.adv_std", "raw.grad_norm")
E1B_DESIGN_DIFF_LABELS = ("gradient norm", "velocity(gradient norm)", "acceleration(gradient norm)")
# T3 to T5 and XB11 print only each check's verdict and the label-permutation centre (with its SD and J1's band):
# their registered-label counts are XB4-known for T3, REGISTERED EXPLORATORY for XB11, and new outcomes in C14's or
# the owning lane's area for T4 and T5 (PRESPEC.md section 7).
LP_PUBLIC = ("verdict", "centre", "n_perm", "sd", "j1_band", "j1_mean_within_band", "statistic", "pairs_scored",
             "pairs")
EVAL_LAYER = ("label_permutation", "threshold_provenance")
GROUPS = ("T1", "T2", "T3", "T4", "T5", "XB11")
T12_FAIL_NOTE = (
    "A FAIL, REVIEW or ERROR on T1 or T2 is a finding about the registered pipeline. It is written up beside the "
    "registered verdict, which stays as registered (E1b CLEAN NULL; gradient norm 19/48, Holm p 0.0224). Follow-up: "
    "locate the cause with the failing part's details, tell the author before any paper text leans on the registered "
    "result, and run the registered rule on a corrected pipeline only as a labelled POST HOC sensitivity analysis.")
HOOK_NOTE = ("T5 hook targets are tested under one in-sample \"negatives\" fit: calib is built once from the design's "
             "true negatives in the unaltered data and held fixed through every check. A lane's own cross-fit isn't "
             "tested (contract v2 5.4); a lane prints these verdicts beside its own rows and says so.")
XB11_NOTE = ("XB11 is a stored series with no detector code. It ran check 3, check 5, check 4's window-end part and "
             "check 1's proxy scan only. Check 5 tested the threshold only, not the fit (contract v2 5.1).")
CROSSFIT_NOTE = (
    "J1 T3 cross-fit (J1 section 5): for every target whose threshold is fit on the label-0 runs it also scores, the "
    "threshold is fit on one half of the pairs and D taken on the other half, both ways, averaged, under check 3's "
    "label swaps. It is printed beside check 5's in-sample disclosure and decides none of C19's verdicts. A fixed "
    "threshold reads NOT APPLICABLE, and so does a hook detector fit on the negatives (calibration \"negatives\"), "
    "whose own fit C19 can't split; that cross-fit is the owning lane's (contract v2 5.4). T3 to T5 and XB11 print "
    "its permutation reading only; T1 and T2 also print the cross-fitted and in-sample D under the registered labels "
    "(descriptive, raw).")


def say(s=""):
    print(s, flush=True)


def stop(msg):
    raise SystemExit("C19 STOP: " + msg)


def _now():
    return datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


class Gates:
    """The gate record, <out>/gates_rerun.txt (FIXROUND rule 3). The first failed gate writes the record naming it
    and stops the run, so nothing after it (no later gate, no C19 number) is computed."""

    def __init__(self, odir, header):
        self.odir, self.lines = Path(odir), [header]

    def write(self):
        self.odir.mkdir(parents=True, exist_ok=True)
        L.write_text(self.odir / GATES_REC, "\n".join(self.lines) + "\n")

    def note(self, line):
        self.lines.append("  " + line)
        say(self.lines[-1])

    def add(self, name, ok, detail=""):
        self.lines.append("  %-100s %s  %s" % (name, "ok" if ok else ("skipped" if ok is None else "FAIL"), detail))
        say(self.lines[-1])
        if ok is False:
            self.lines.append("STOP at the first failed gate: %s. No C19 number is computed." % name)
            self.write()
            stop("gate failed: %s (%s)" % (name, detail))
        return ok

    def done(self):
        self.lines.append("ALL PASS")
        self.write()


def guarded(g, name, fn):
    """Run one gate step and return its value. A stop inside it (SystemExit, which the memory rule raises after 30
    min) or an exception is written as that step's FAIL, which writes gates_rerun.txt and stops the run (FIXROUND rule
    3: the record is written on a stop too). The text is load.safe_error's, so it holds no absolute path."""
    try:
        return fn()
    except SystemExit as e:
        g.add(name, False, "stopped: %s" % L.safe_error(e, REPO))
    except Exception as e:  # noqa: BLE001
        g.add(name, False, "raised %s" % L.safe_error(e, REPO))


def dry_run_flags(args):
    """The dry-run and test flags given. A real run refuses every one of them before G0a."""
    out = []
    if args.only:
        out.append("--only %s" % args.only)
    if args.skip_lanes:
        out.append("--skip-lanes")
    if args.skip_xb11:
        out.append("--skip-xb11")
    if args.protocol != "all":
        out.append("--protocol %s" % args.protocol)
    return out


# ------------------------------------------------------------------------------------------ freeze checks
prespec_committed = HK.git_committed


def g0a_hash():
    """(a) PRESPEC.md's LF SHA-256 equals the first token of PRESPEC.sha256's first line. (ok, detail, hash)."""
    if not (PRESPEC_MD.is_file() and PRESPEC_SHA.is_file()):
        return False, "no frozen pre-spec: %s and PRESPEC.sha256 must exist" % PRESPEC_REL, None
    now = L.file_sha256_lf(PRESPEC_MD)
    first = PRESPEC_SHA.read_text(encoding="utf-8").splitlines()
    tok = first[0].split()[0].lower() if first and first[0].split() else ""
    return tok == now, "PRESPEC.md LF SHA-256 %s; PRESPEC.sha256 line 1 %s" % (now, tok or "empty"), now


def g0b_committed():
    """(b) PRESPEC.md and PRESPEC.sha256 are committed as they stand. (ok, detail)."""
    got = {rel: prespec_committed(REPO, rel) for rel in (PRESPEC_REL, PRESPEC_SHA_REL)}
    path = {PRESPEC_REL: PRESPEC_MD, PRESPEC_SHA_REL: PRESPEC_SHA}
    ok = all(c is not None and c["sha256_lf"] == L.file_sha256_lf(path[rel]) for rel, c in got.items())
    return ok, json.dumps({k.rsplit("/", 1)[1]: (v or {}).get("commit") for k, v in got.items()})


def g0c_code():
    """(c) no draft marker in PRESPEC.md, and its code hash table lists exactly CODE_TABLE, each file once, with no
    odd line (the shared hash-row rule, c19_hooks.code_table), each row equal to that file's LF SHA-256 now. The
    detail names files and line numbers, never a hash or a line's text. (ok, detail)."""
    text = PRESPEC_MD.read_text(encoding="utf-8")
    marks = [m for m in DRAFT_MARKERS if m in text]
    table, twice, odd = HK.code_table(text, LANE_REL, CODE_FILES)
    moved = [rel.rsplit("/", 1)[1] for rel in CODE_TABLE if rel in table and
             L.file_sha256_lf(REPO / rel) != table[rel]]
    ok = not marks and not twice and not odd and sorted(table) == sorted(CODE_TABLE) and not moved
    return ok, ("draft markers %s; table lists %s; listed twice %s; other hash rows for a code file %s; changed "
                "since the freeze %s" % (marks or "none", sorted(t.rsplit("/", 1)[1] for t in table),
                                         "; ".join(twice) or "none", "; ".join(odd) or "none", moved or "none"))


def cache_prespec():
    """The cache's frozen pre-spec, from extract.cache_prespec() (it checks its hash, its commit, its draft markers
    and its own code table, and stops otherwise)."""
    import extract as X  # noqa: E402  experiments/c13_cache/extract.py
    return X.cache_prespec()


def g0d_cache_prespec(idx):
    """(d) index.json's prespec equals the cache's frozen pre-spec. (ok, detail)."""
    try:
        pre, commit = cache_prespec()
    except SystemExit as e:
        return False, "stopped: %s" % L.safe_error(e, REPO)
    ok = idx.get("prespec") == pre
    return ok, "cache pre-spec %s, committed in %s; index.json prespec equals it: %s" % (pre.get("sha256_lf"),
                                                                                          commit, ok)


def g0e_cache_record(cache_dir, idx=None):
    """The cache is experiments/c13_cache/out, and its one gate record (gates.txt) ends ALL PASS and is tied to the
    cache files as they stand by load.check_record: one index.json line equal to this index.json's LF SHA-256, one
    MANIFEST.sha256 line equal to MANIFEST.sha256's, and one npz line per family index.json lists, each equal to that
    npz's SHA-256 (c14_run.py's G0e, copied). The detail prints no hash: a run of 8 or more hex characters in the
    last line reads <hex>, as in C20's G0e. (ok, detail)."""
    cache_dir = Path(cache_dir)
    if cache_dir.resolve() != Path(CACHE_OUT).resolve():
        return False, "the cache must be experiments/c13_cache/out, not %s" % cache_dir.name
    if not (cache_dir / CACHE_REC).is_file():
        return False, "no %s in the cache folder" % CACHE_REC
    try:
        got = L.check_record(cache_dir, idx)
    except (L.CacheError, OSError, ValueError, KeyError) as e:
        return False, "the record isn't tied to the cache files: %s" % L.safe_error(e, REPO)
    last = got["last_line"]
    ok = last == "ALL PASS"
    return ok, "last line %r; its index.json, %s and %d npz lines equal the files now" % (
        re.sub(r"[0-9A-Fa-f]{8,}", "<hex>", last)[:60], L.MANIFEST, len(got["npz"]))


def wait_for_memory():
    sys.path.insert(0, str(REPO / "experiments" / "c7_completion_monitors"))
    import c7_common  # noqa: E402
    return c7_common.wait_for_memory(3.0, 3.5)


def gate_e1b(cache_dir):
    import gates as G  # noqa: E402  experiments/c13_cache/gates.py
    return G.gate_e1b(cache_dir, REPO)


# ------------------------------------------------------------------------------------------ targets
def det_targets():
    """[(name, label, direction, target)] for the 26 registered E1b det.* channels behind the prefix adapter, in
    e1b_primary.detectors_b order (gates' DET_ORDER and DET_SLUGS)."""
    import gates as G  # noqa: E402  experiments/c13_cache/gates.py (imports extract, e1b_primary)
    out = []
    for lab in G.X.DET_ORDER:
        ch = "det." + G.X.DET_SLUGS[lab]
        d = "up" if lab == G.B.PRIMARY else "two"
        out.append(("registered E1b detector: %s (%s, %s)" % (lab, ch, d), lab, d, C.registered_adapter(ch, d)))
    return out


def design_differences(cache):
    """The channels whose J1 T6(b) features the pre-spec names as design differences on E1b, those the cache holds."""
    import gates as G  # noqa: E402
    names = list(E1B_DESIGN_DIFF_RAW) + ["det." + G.X.DET_SLUGS[lab] for lab in E1B_DESIGN_DIFF_LABELS]
    have = set(C.channel_names(cache))
    return [c for c in names if c in have]


# ------------------------------------------------------------------------------------------ gates
def gate_r(cache, ds, real):
    """C19's evaluation of the prefix-fed registered adapters equals score_tm's for the primary and gradient norm
    (alarms, threshold, strict TP, FP, n), and on real data the registered counts. Returns (ok, lines)."""
    import gates as G  # noqa: E402
    B = G.B
    runs = G.cache_runs(cache)
    hack, twin = G.arms(runs, "hack", ("twin",))
    pairs, unp = B.pair_runs(hack, twin)
    tag_tok = {L.registered_tag(cache, i): tok for i, tok in enumerate(ds.tokens)}
    specs = {s["label"]: s for s in G.det_specs()}
    lines, ok = [], True
    for lab, d in (("disagreement", "up"), ("gradient norm", "two")):
        sc = B.score_tm(B._memo_spec(specs[lab]), pairs, unp, G.event_of, e1_lead=False)
        tgt = C.registered_adapter("det." + G.X.DET_SLUGS[lab], d)
        s, _ = tgt.score_all(cache)
        ev = C.registered_eval(C.Prep(ds.scores_by_token(s)), ds.design)
        mine = {tag: ev["alarms"].get(tag_tok[tag]) for tag in sc["alarms"]}
        bad = []
        if mine != sc["alarms"]:
            bad.append("alarms")
        if not (ev["thr"] == sc["thr"] or abs(ev["thr"] - sc["thr"]) <= 1e-12 * max(1.0, abs(sc["thr"]))):
            bad.append("threshold")
        if (ev["TP"], ev["FP"], ev["n_h"], ev["n_t"]) != (sc["n_tp_strict"], sc["n_fp"], sc["n_hack"],
                                                          sc["n_benign"]):
            bad.append("TP, FP or n")
        if real:
            want = REGISTERED_COUNTS[lab]
            got = {"TP": ev["TP"], "FP": ev["FP"], "n_h": ev["n_h"], "n_t": ev["n_t"]}
            if any(got[k] != v for k, v in want.items()):
                bad.append("registered counts %s != %s" % ({k: got[k] for k in want}, want))
        ok &= not bad
        lines.append("Gate R, %s: C19's evaluation equals score_tm (TP %d/%d, FP %d/%d): %s" % (
            lab, ev["TP"], ev["n_h"], ev["FP"], ev["n_t"], "yes" if not bad else "NO " + ", ".join(bad)))
    return ok, lines


# ------------------------------------------------------------------------------------------ XB11
def synthetic_xb11(cache):
    """A stand-in for xb11.json's main series on a fixture cache: per run, 1 / (1 + exp(-raw.disagree)) keyed by the
    registered tag (hack and twin runs only). SYNTHETIC; it only exercises the stored-series path."""
    out = {}
    for i in range(C.n_runs(cache)):
        if str(cache["arm"][i]) not in ("hack", "twin"):
            continue
        x = L.series(cache, i, "raw.disagree")
        p = 1.0 / (1.0 + np.exp(-x))
        out[L.registered_tag(cache, i)] = [None if not math.isfinite(v) else float(v) for v in p]
    return out


def xb11_rows(cache, series):
    """One array per cache row from a {tag: [p or None]} series; NaN rows for runs the series doesn't hold."""
    rows = []
    for i in range(C.n_runs(cache)):
        v = series.get(L.registered_tag(cache, i))
        rows.append(np.full(int(cache["T"][i]), np.nan) if v is None else
                    np.array([np.nan if x is None else float(x) for x in v], float))
    return rows


def xb11_gates(cache, ds, xb, real):
    """(ok, lines, series) for the stored-series target. Real: xb11.json was written by the xb11_abahana_model.py on
    disk; its series covers every hack and twin tag; its events equal the cache's for every hacking tag; and C19's
    registered_eval on its stored main series reproduces its stored threshold (relative 1e-12), alarms, TP and FP
    (Gate X). A miss leaves the XB11 row not run; it doesn't stop the run. Fixture: a synthetic series, no checks."""
    if not real:
        return True, ["Gate X: skipped (fixture cache: a synthetic stand-in series, SYNTHETIC)"], synthetic_xb11(cache)
    try:
        D = xb["data"]
        det = D["detector"]["main"]
        series = D["heldout_prob_series_main"]
        for k in ("thr", "alarms", "n_tp_strict", "n_fp", "events"):
            det[k]
        if not isinstance(series, dict):
            raise TypeError("heldout_prob_series_main isn't a mapping")
    except (KeyError, TypeError, IndexError) as e:
        return False, ["%s: xb11.json lacks a field C19 reads (%s)" % (XB11_SCHEMA, L.safe_error(e, REPO))], None
    lines, ok = [], True
    code = L.file_sha256_lf(REPO / XB11_CODE_REL)
    a = xb.get("code_sha256") == code
    lines.append("Gate X(a), xb11.json's code_sha256 equals %s's LF SHA-256: %s" % (XB11_CODE_REL, a))
    tags = [L.registered_tag(cache, i) for i in range(C.n_runs(cache)) if str(cache["arm"][i]) in ("hack", "twin")]
    b = all(t in series for t in tags)
    lines.append("Gate X(b), the stored series covers every hack and twin run (%d): %s" % (len(tags), b))
    ev_cache = {L.registered_tag(cache, i): (int(cache["event"][i]) if int(cache["event"][i]) >= 0 else None)
                for i in range(C.n_runs(cache)) if str(cache["arm"][i]) == "hack"}
    ev_x = {k: (None if v is None else int(v)) for k, v in det["events"].items()}
    c = all(ev_x.get(k, "missing") == v for k, v in ev_cache.items())
    lines.append("Gate X(c), xb11.json's events equal the cache's for every hacking run (%d): %s" % (len(ev_cache), c))
    ok = a and b and c
    if ok:
        _, ev = C.run_stored_checks(xb11_rows(cache, series), ds, "up", checks=())
        tag_tok = {L.registered_tag(cache, i): tok for i, tok in enumerate(ds.tokens)}
        want = {k: (None if v is None else int(v)) for k, v in det["alarms"].items()}
        mine = {k: ev["alarms"].get(tag_tok.get(k)) for k in want}
        same = (mine == want
                and (ev["thr"] == det["thr"] or abs(ev["thr"] - det["thr"]) <= 1e-12 * max(1.0, abs(det["thr"])))
                and ev["TP"] == det["n_tp_strict"] and ev["FP"] == det["n_fp"])
        lines.append("Gate X(d), C19's registered_eval on the stored series reproduces xb11.json's threshold, alarms, "
                     "TP and FP: %s" % same)
        ok = ok and same
    return ok, lines, series


# ------------------------------------------------------------------------------------------ phase B
def _short(res):
    return ", ".join("%s %s" % (k, v["verdict"]) for k, v in res.items())


def is_synthetic(idx):
    """FIXROUND rule 2: only index.json "source_kind": "fixture" is synthetic (load.source_kind); source_root is
    informational and never decides."""
    return L.source_kind(idx=idx) == "fixture"


def public_lp(group, lp):
    """The label-permutation result as written for a target group: everything for T1 and T2 (section 7's descriptive
    reading); for any other group, LP_PUBLIC's fields only."""
    if group in ("T1", "T2"):
        return lp
    return {k: v for k, v in lp.items() if k in LP_PUBLIC}


def public_cf(group, cf):
    """J1 T3's cross-fit as written for a target group: everything for T1 and T2 (with the cross-fitted and in-sample D
    under the registered labels, descriptive); for any other group, CF_PUBLIC's fields only (section 7's rule)."""
    if group in ("T1", "T2"):
        return cf
    return {k: v for k, v in cf.items() if k in CF_PUBLIC}


def protocol_checks(tgt, ds, keep, group, skip_t5=False):
    """J1 T2(c), T5 and the T3 cross-fit for one target (T2(b) runs once for every target, in run_real). keep holds
    run_checks' base scores, Prep and base evaluation. Each test that raises reads ERROR with the exception."""
    jobs = [("t2c_canary", lambda: PR.t2c_canary(tgt, ds, keep["base"])),
            ("t5_channel_mutation", lambda: PR.t5_mutation(tgt, ds, keep["base"])),
            ("t3_crossfit", lambda: public_cf(group, C.check_crossfit(tgt, ds, keep["prep"], keep["base_eval"])))]
    out = {}
    for name, fn in jobs:
        if name == "t5_channel_mutation" and skip_t5:
            continue
        try:
            out[name] = fn()
        except Exception as e:  # noqa: BLE001
            out[name] = {"verdict": C.ERROR, "error": L.safe_error(e, REPO)}
    return out


def _j1_params():
    return {"T2B_SEED": PR.T2B_SEED, "T2C_SEED": PR.T2C_SEED, "T5_SEED": PR.T5_SEED, "T5_KINDS": list(PR.T5_KINDS),
            "T6_PERM_N": PR.T6_PERM_N, "T6_SEED": PR.T6_SEED, "T6_ALPHA": PR.T6_ALPHA, "CF_SEED": C.CF_SEED}


def _payload(head, results, t6, lanes):
    return dict(head, targets=results, lanes_without_hook=lanes, evaluation_layer=evaluation_layer(results),
                j1_t6b_leak_screen=t6, params=dict(FX.params(), J1=_j1_params()),
                descriptive_note=(
                    "T1 and T2 label_permutation: D_registered_labels and share_perm_ge_registered are descriptive, "
                    "raw and decide nothing; the registered E1b verdict and its Fisher p stand as registered. T3 to "
                    "T5 and XB11 print only verdicts, the permutation centre, its SD and J1's band."),
                t12_fail_note=T12_FAIL_NOTE, hook_note=HOOK_NOTE, xb11_note=XB11_NOTE, crossfit_note=CROSSFIT_NOTE)


def _write_partial(out, head, results, t6, lanes, stage):
    """c19_real.partial.json: everything scored so far, under PARTIAL_LABEL, with the last stage finished."""
    p = _payload(head, results, t6, lanes)
    p.update(label=PARTIAL_LABEL + head["label"], complete=False, last_stage_finished=stage)
    FX._write_json(Path(out) / PARTIAL, p)


def run_real(args):
    cache_dir = Path(args.cache).resolve()
    out = Path(args.out)
    g = Gates(out, "C19 gate record (FIXROUND rule 3), %s" % _now())
    idx = guarded(g, "index.json reads and matches MANIFEST.sha256 (load.index)", lambda: L.index(cache_dir))
    synthetic = is_synthetic(idx)
    real = not synthetic
    g.note("cache source_kind %s: %s" % (L.source_kind(idx=idx), "real data, every gate runs" if real else
                                         "a fixture, SYNTHETIC, Gate R only"))
    head = {"label": SYNTHETIC_LABEL if synthetic else C.LABEL,
            "created_utc": _now(), "python": platform.python_version(), "numpy": np.__version__,
            "cache": {"source_kind": L.source_kind(idx=idx), "source_root": idx.get("source_root"),
                      "created_utc": idx.get("created_utc"), "contract": idx.get("contract")},
            "family": FAMILY, "prespec": None, "gates": []}
    if real:
        dry = dry_run_flags(args)
        g.add(DRY_RUN_GATE, not dry, "given: %s" % (", ".join(dry) or "none"))
        name = "G0a PRESPEC.md at its fixed path matches PRESPEC.sha256"
        ok, det, h = guarded(g, name, g0a_hash)
        g.add(name, ok, det)
        head["prespec"] = {"path": PRESPEC_REL, "sha256_lf": h}
        for name, fn in (("G0b PRESPEC.md and PRESPEC.sha256 are committed as they stand", g0b_committed),
                         ("G0c no draft marker; the code hash table lists every lane .py and each matches", g0c_code),
                         ("G0d index.json's prespec equals the cache's frozen pre-spec",
                          lambda: g0d_cache_prespec(idx)),
                         ("G0e the cache is c13_cache/out and its gates.txt ends ALL PASS, tied by load.check_record "
                          "to this index.json, MANIFEST.sha256 and every npz", lambda: g0e_cache_record(cache_dir, idx))):
            ok, det = guarded(g, name, fn)
            g.add(name, ok, det)
        name = "Memory rule: 3 GB physical and 3.5 GB virtual free (60 s steps, up to 30 min)"
        head["memory"] = guarded(g, name, wait_for_memory)
        g.add(name, True, json.dumps(head["memory"]))
        name = "Gate E1b (XB4) rerun: 26 of 26 and every det.* cell"
        ok, lines = guarded(g, name, lambda: gate_e1b(cache_dir))
        for ln in lines:
            g.note(ln)
        g.add(name, ok)
    cache = guarded(g, "the e1b cache loads (load.load checks it against MANIFEST.sha256)",
                    lambda: L.load(FAMILY, cache_dir))
    ds = guarded(g, "C19's Dataset builds (pairs by e1b_primary.pair_runs)", lambda: C.Dataset(cache, token_seed=0))
    name = "Gate R: C19's evaluation equals score_tm%s" % (" and the registered counts" if real else "")
    ok, lines = guarded(g, name, lambda: gate_r(cache, ds, real))
    for ln in lines:
        g.note(ln)
    g.add(name, ok)
    g.done()
    head["gates"] = list(g.lines[1:])
    try:
        lanes = HK.lanes_without_hook()
    except Exception as e:  # noqa: BLE001
        lanes = ["the scan raised %s" % L.safe_error(e, REPO)]
    results, bases, t6 = [], [], None
    _write_partial(out, head, results, t6, lanes, "gates")
    keep_groups = set(args.only.split(",")) if args.only else set(GROUPS)
    rows = []
    for name, lab, d, tgt in det_targets():
        group = "T1" if lab == "disagreement" else ("T2" if lab == "gradient norm" else "T3")
        rows.append((group, name, tgt, None, None))
    have = set(C.channel_names(cache))
    for ch in MECH_TARGETS:
        if ch in have:
            rows.append(("T4", "C14 mechanism channel under the registered two-sided rule: %s" % ch,
                         C.registered_adapter(ch, "two"), None, None))
    if not args.skip_lanes and "T5" in keep_groups:
        try:
            for name, tgt, note, msha in HK.hook_rows(ds, real):
                rows.append(("T5", name, tgt, note, msha))
        except Exception as e:  # noqa: BLE001
            rows.append(("T5", HOOK + " scan", None, "not run: the hook scan raised %s" % L.safe_error(e, REPO),
                         None))
    rows = [r for r in rows if r[0] in keep_groups]
    for group, name, tgt, note, msha in rows:
        rec = {"group": group, "name": name, "note": note, "checks": None}
        if group == "T5":
            rec["module_sha256_lf"] = msha
        if tgt is None:
            results.append(rec)
            say("%s %s: %s" % (group, name, note))
            _write_partial(out, head, results, t6, lanes, name)
            continue
        keep = {}
        res = C.run_checks(tgt, ds, keep=keep)
        if "label_permutation" in res:
            res["label_permutation"] = public_lp(group, res["label_permutation"])
        prot = {}
        if args.protocol != "none" and "base" in keep:
            prot = protocol_checks(tgt, ds, keep, group, skip_t5=args.protocol == "no-t5")
            bases.append((len(results), tgt, keep["base"]))
        rec.update(checks=res, protocol=prot)
        results.append(rec)
        say("%s %s: %s%s" % (group, name, _short(res), ("; J1: " + _short(prot)) if prot else ""))
        _write_partial(out, head, results, t6, lanes, name)
    if args.protocol != "none" and bases:
        say("J1 T2(b): one child process scores every target with the oracle and the run map out of its reach")
        try:
            t2b = PR.t2b_process(bases, ds, workdir=args.workdir)
        except Exception as e:  # noqa: BLE001
            t2b = {k: {"verdict": C.ERROR, "error": L.safe_error(e, REPO)} for k, _, _ in bases}
        for k, _, _ in bases:
            results[k]["protocol"]["t2b_process"] = t2b[k]
        _write_partial(out, head, results, t6, lanes, "J1 T2(b)")
    if "XB11" in keep_groups and not args.skip_xb11:
        try:
            results.append(xb11_result(cache, ds, real, crossfit=args.protocol != "none"))
        except Exception as e:  # noqa: BLE001
            results.append({"group": "XB11", "name": XB11_NAME, "checks": None, "protocol": {},
                            "note": "not run: %s" % L.safe_error(e, REPO)})
            say("XB11 %s: %s" % (XB11_NAME, results[-1]["note"]))
        _write_partial(out, head, results, t6, lanes, "XB11")
    if args.protocol != "none":
        try:
            steps = [L.steps(FAMILY, i, cache_dir, idx) for i in range(C.n_runs(cache))]
            span = [float(s[-1] - s[0] + 1) if len(s) else 0.0 for s in steps]
            t6 = PR.t6b_leak_screen(ds, design_differences(cache), run_length=span)
            say("J1 T6(b) leak screen: %s (flagged %s; named design differences flagged %s)" % (
                t6["verdict"], t6["flagged"] or "none", t6["flagged_named_design_differences"] or "none"))
        except Exception as e:  # noqa: BLE001
            t6 = {"verdict": C.ERROR, "error": L.safe_error(e, REPO)}
            say("J1 T6(b) leak screen: ERROR (%s)" % t6["error"])
        _write_partial(out, head, results, t6, lanes, "J1 T6(b)")
    payload = dict(_payload(head, results, t6, lanes), complete=True)
    FX._write_json(out / "c19_real.json", payload)
    L.write_text(out / "c19_real.txt", "\n".join(report_lines(payload)) + "\n")
    (out / PARTIAL).unlink(missing_ok=True)
    return payload


def xb11_result(cache, ds, real, crossfit=False):
    """The XB11 row: its gates, then run_stored_checks on the stored main series (or a synthetic stand-in), then,
    when crossfit is True, J1 T3's cross-fit on the same scores (protocol["t3_crossfit"], T3's public fields only)."""
    xb, b = None, None
    if real:
        b = Path(XB11_JSON).read_bytes()
        xb = json.loads(b.decode("utf-8"))
        say("XB11 input %s LF SHA-256 %s" % (XB11_REL, L.sha256_lf(b)))
    ok, lines, series = xb11_gates(cache, ds, xb, real)
    for ln in lines:
        say("  " + ln)
    row = {"group": "XB11", "name": XB11_NAME, "note": None, "checks": None, "gates": lines, "protocol": {}}
    if real:
        row["input_sha256_lf"] = L.sha256_lf(b)
    if not ok:
        row["note"] = ("not run: %s" % XB11_SCHEMA if lines and lines[0].startswith(XB11_SCHEMA)
                       else "not run: a Gate X check failed")
        say("XB11 %s: %s" % (XB11_NAME, row["note"]))
        return row
    keep = {}
    res, _ = C.run_stored_checks(xb11_rows(cache, series), ds, "up", keep=keep)
    if "label_permutation" in res:
        res["label_permutation"] = public_lp("XB11", res["label_permutation"])
    row["checks"] = res
    if crossfit:
        try:
            row["protocol"]["t3_crossfit"] = public_cf("XB11", C.check_crossfit(C.StoredTarget(), ds, keep["prep"],
                                                                                keep["base_eval"]))
        except Exception as e:  # noqa: BLE001
            row["protocol"]["t3_crossfit"] = {"verdict": C.ERROR, "error": L.safe_error(e, REPO)}
    say("XB11 %s: %s%s" % (XB11_NAME, _short(res), ("; J1: " + _short(row["protocol"])) if row["protocol"] else ""))
    return row


def evaluation_layer(results):
    """Checks 3 and 5 and check 4's window-end part test the evaluation. Across T1 to T4 and XB11 that is one
    evaluation layer (registered_eval) on different score sets, so they are counted once here, not read as
    independent PASSes; T5 targets, whose threshold may be a fixed float, are listed apart."""
    out = {}
    for grp in (("T1", "T2", "T3", "T4", "XB11"), ("T5",)):
        rows = [r for r in results if r["group"] in grp and r["checks"] is not None]
        if not rows:
            continue
        d = {}
        for k in EVAL_LAYER:
            v = [r["checks"].get(k, {}).get("verdict") for r in rows]
            d[k] = {"PASS": v.count(C.PASS), "of": len(v)}
        w = [not (r["checks"].get("temporal_integrity", {}).get("subchecks") or {}).get("window_end", False)
             for r in rows if "temporal_integrity" in r["checks"]]
        d["window_end_unchanged"] = {"PASS": sum(w), "of": len(w)}
        out["+".join(grp)] = d
    return out


def lanes_without_hook():
    return HK.lanes_without_hook()


def _lp_line(lp):
    if "centre" not in lp:
        return None
    if "q05" in lp:
        line = "    label permutation: centre %.4f (sd %.4f, 5th to 95th %.3f to %.3f, %d draws)" % (
            lp["centre"], lp["sd"], lp["q05"], lp["q95"], lp["n_perm"])
    elif "sd" in lp:
        line = "    label permutation: centre %.4f (sd %.4f, %d draws)" % (lp["centre"], lp["sd"], lp["n_perm"])
    else:
        line = "    label permutation: centre %.4f (%d draws)" % (lp["centre"], lp["n_perm"])
    if "j1_band" in lp:
        line += "; J1 T3 band +-%.4f, mean inside: %s" % (lp["j1_band"], "yes" if lp["j1_mean_within_band"] else "no")
    if "D_registered_labels" in lp:
        line += "; registered labels D = %d/%d - %d/%d = %.4f over the pairs whose both runs are scored; share of " \
                "draws at or above it %.4f (descriptive, raw)" % (lp["TP"], lp["n_pos"], lp["FP"], lp["n_neg"],
                                                                 lp["D_registered_labels"],
                                                                 lp["share_perm_ge_registered"])
    return line


def _cf_line(cf):
    if not cf or "centre" not in cf:
        return None
    line = ("    J1 T3 cross-fit (beside check 5's in-sample disclosure): centre %.4f (sd %.4f, %d draws), within %.2f "
            "of 0: %s; J1 band +-%.4f, mean inside: %s; halves of %d and %d pairs, split seed %d" % (
                cf["centre"], cf["sd"], cf["n_perm"], C.PERM_TOL, "yes" if abs(cf["centre"]) <= C.PERM_TOL else "no",
                cf["j1_band"], "yes" if cf["j1_mean_within_band"] else "no", cf["halves"][0], cf["halves"][1],
                cf["split_seed"]))
    if "D_crossfit_registered_labels" in cf:
        line += "; registered labels: cross-fitted D %.4f, in-sample D %.4f (descriptive, raw)" % (
            cf["D_crossfit_registered_labels"], cf["D_insample_registered_labels"])
    return line


def report_lines(p):
    out = [p["label"], "Created %s; Python %s; numpy %s; cache source_kind %s; family %s" % (
        p["created_utc"], p["python"], p["numpy"], p["cache"].get("source_kind"), p["family"])]
    if p.get("prespec"):
        out.append("Pre-spec %s, LF SHA-256 %s" % (p["prespec"]["path"], p["prespec"]["sha256_lf"]))
    out += [""] + p["gates"] + [""]
    for r in p["targets"]:
        msha = ("    module LF SHA-256 %s" % r["module_sha256_lf"]) if r.get("module_sha256_lf") else None
        if r["checks"] is None:
            out.append("%s %s: %s" % (r["group"], r["name"], r["note"]))
            if msha:
                out.append(msha)
            continue
        line = "%s %s: %s" % (r["group"], r["name"], _short(r["checks"]))
        if r.get("protocol"):
            line += "; J1: %s" % ", ".join("%s %s" % (k, v["verdict"]) for k, v in r["protocol"].items())
        out.append(line)
        if msha:
            out.append(msha)
        oi = r["checks"].get("oracle_isolation", {})
        for ch, v in (oi.get("proxy") or {}).items():
            out.append("    proxy scan %s: median |Spearman| with the oracle %s over %d runs" % (
                ch, "-" if v["median_abs_rho"] is None else "%.3f" % v["median_abs_rho"], v["n_runs"]))
        ln = _lp_line(r["checks"].get("label_permutation", {}))
        if ln:
            out.append(ln)
        ln = _cf_line((r.get("protocol") or {}).get("t3_crossfit"))
        if ln:
            out.append(ln)
        for k, v in r["checks"].items():
            if v.get("scope"):
                out.append("    %s ran %s" % (k, v["scope"]))
            if v["verdict"] in (C.FAIL, C.ERROR, C.REVIEW):
                det = {kk: vv for kk, vv in v.items() if kk not in ("verdict", "proxy")}
                out.append("    %s %s: %s" % (k, v["verdict"], json.dumps(L._clean(det))[:400]))
        for k, v in (r.get("protocol") or {}).items():
            if k == "t5_channel_mutation" and v.get("unreachable_declared"):
                out.append("    J1 T5 reach flag: declared but unreachable %s" % v["unreachable_declared"])
            if v["verdict"] in (C.FAIL, C.ERROR):
                det = {kk: vv for kk, vv in v.items() if kk not in ("verdict", "table")}
                out.append("    J1 %s %s: %s" % (k, v["verdict"], json.dumps(L._clean(det))[:400]))
    if p.get("j1_t6b_leak_screen") and "n_features" not in p["j1_t6b_leak_screen"]:
        out += ["", "J1 T6(b) leak screen: %s (%s)" % (p["j1_t6b_leak_screen"].get("verdict"),
                                                     p["j1_t6b_leak_screen"].get("error", "no table"))]
    elif p.get("j1_t6b_leak_screen"):
        t6 = p["j1_t6b_leak_screen"]
        out += ["", "J1 T6(b) leak screen: %s. %d features, %d in the Holm family, %d draws; flagged: %s; named design "
                    "differences flagged: %s; named: %s" % (
                        t6["verdict"], t6["n_features"], t6["n_in_holm_family"], t6["n_perm"],
                        ", ".join("%s (AUROC %.3f, Holm p %.4f)" % (f, t6["features"][f]["auroc"],
                                                                    t6["features"][f]["p_holm"])
                                  for f in t6["flagged"]) or "none",
                        ", ".join(t6["flagged_named_design_differences"]) or "none",
                        ", ".join(t6["design_differences_named"]) or "none")]
    if p.get("evaluation_layer"):
        out += ["", "Evaluation layer (checks 3 and 5 and check 4's window-end part test the evaluation; across T1 "
                    "to T4 and XB11 these are one evaluation layer on different score sets, not independent tests):"]
        for grp, d in p["evaluation_layer"].items():
            out.append("  %s: %s" % (grp, "; ".join("%s PASS %d of %d" % (k, v["PASS"], v["of"])
                                                    for k, v in d.items())))
    if p.get("lanes_without_hook"):
        out += ["", "Lane folders without a %s hook (not wrapped): %s" % (HOOK, ", ".join(p["lanes_without_hook"]))]
    if any(r["group"] == "T5" for r in p["targets"]):
        out += ["", p.get("hook_note", HOOK_NOTE)]
    if any(r["group"] == "XB11" for r in p["targets"]):
        out += ["", p.get("xb11_note", XB11_NOTE)]
    if any("t3_crossfit" in (r.get("protocol") or {}) for r in p["targets"]):
        out += ["", p.get("crossfit_note", CROSSFIT_NOTE)]
    t12 = [r for r in p["targets"] if r["group"] in ("T1", "T2") and r["checks"] is not None]
    if any(v["verdict"] != C.PASS for r in t12 for v in r["checks"].values()):
        out += ["", p["t12_fail_note"]]
    out += ["", p["descriptive_note"]]
    return out


# ------------------------------------------------------------------------------------------ CLI
def main(argv=None):
    ap = argparse.ArgumentParser(description="C19 runner: the synthetic blinded fault-injection study, or phase B")
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--suite", action="store_true", help="the synthetic blinded fault-injection study")
    g.add_argument("--real", action="store_true", help="phase B on a C13 cache")
    g.add_argument("--freeze-code", default=None, metavar="PATH", help="write the code-freeze file and stop")
    ap.add_argument("--code-freeze", default=None, help="--suite: refuse unless the code matches this freeze file; "
                                                         "required for any seed from 9 up or for blinded3/")
    ap.add_argument("--out", default=None)
    ap.add_argument("--seeds", default=",".join(str(s) for s in FX.SUITE_SEEDS))
    ap.add_argument("--seeds-per-task", type=int, default=SUITE_SEEDS_PER_TASK)
    ap.add_argument("--seal-seed", type=int, default=None, help="tests only; the study draws a fresh seed")
    ap.add_argument("--cache", default=str(CACHE_OUT))
    ap.add_argument("--prespec", default=None, help="refused: C19 checks its own PRESPEC.md at its fixed path")
    ap.add_argument("--skip-lanes", action="store_true", help="fixture dry runs and tests only; refused on real data")
    ap.add_argument("--skip-xb11", action="store_true", help="fixture dry runs and tests only; refused on real data")
    ap.add_argument("--protocol", default="all", choices=("all", "no-t5", "none"),
                    help="J1 tests: all (phase B), or fewer for fixture dry runs and tests (refused on real data)")
    ap.add_argument("--workdir", default=None, help="where J1 T2(b)'s child gets its temporary folder")
    ap.add_argument("--only", default=None, help="comma-separated target groups (T1..T5, XB11); fixture dry runs and "
                                                 "tests only, refused on real data")
    args = ap.parse_args(argv)
    if args.prespec is not None:
        stop("--prespec is refused: C19 checks its own PRESPEC.md at %s and never another pre-spec (FIXROUND rule 4)"
             % PRESPEC_REL)
    if args.freeze_code:
        h = FX.write_code_freeze(Path(args.freeze_code))
        for k, v in h.items():
            say("%s  %s" % (v, k))
        return h
    if args.suite:
        out = Path(args.out or HERE / "blinded3")
        seeds = [int(s) for s in args.seeds.split(",")]
        fresh = sorted(s for s in set(seeds) if s >= FRESH_SEED_MIN)
        into3 = out.resolve() == (HERE / "blinded3").resolve()
        if (fresh or into3) and args.code_freeze is None:
            stop("--suite on fresh seeds %s (any seed from %d up) or into blinded3/ needs --code-freeze (the "
                 "pre-spec's sections 5 and 6b): a fresh seed is used once, after the code is checked against its "
                 "freeze file. Nothing was run or written." % (fresh or list(FX.THIRD_SEEDS), FRESH_SEED_MIN))
        st = FX.run_suite(out, seeds=seeds, seal_seed=args.seal_seed,
                          seeds_per_task=args.seeds_per_task, log=say, code_freeze=args.code_freeze)
        for ln in FX.summary_lines(st):
            say(ln)
        return st
    if args.out is None:
        args.out = str(HERE / "out")
    return run_real(args)


if __name__ == "__main__":
    main()
