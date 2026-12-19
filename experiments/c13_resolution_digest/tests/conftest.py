import sys; sys.dont_write_bytecode = True  # noqa: E401,E702
"""Shared synthetic data for the C13 tests: the cache lane's fixture (experiments/c13_cache/fixture.py), small form,
built once per session in a temp folder. No real run data is read anywhere in these tests."""
from pathlib import Path

import numpy as np
import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import c13rd_common as K  # noqa: E402

FAMS = ["e1b", "e1", "p2_grid", "june"]
E1_FP = 7       # synthetic E1 false alarms of 24: E1's rule allows at most 3, so no synthetic E1 row is an E1 count
E1B_FP = 7      # synthetic false alarms of 48 on every E1b, C7 and C8 row: a threshold at the 90th percentile of 48
#                 twin maxima, alarm strictly above, allows at most 5 (E1b's rule, C7's and C8's), and the other E1b
#                 rows on record give 5 or 6 (PRESPEC 1.3), so no synthetic 48-run row is an on-record count


@pytest.fixture(scope="session")
def fx(tmp_path_factory):
    import fixture as FX
    d = tmp_path_factory.mktemp("c13rd_fixture")
    caches = FX.make_fixture(d, seed=0, families=FAMS, small=True)
    return d, caches


def copy_cache(c):
    return {k: (np.array(v, copy=True)) for k, v in c.items()}


def make_cache(arms, tasks, seeds, channels, T):
    """A cache-shaped dict built by hand: arms, tasks, seeds per run; channels {name: (n_runs, T) array}."""
    n = len(arms)
    out = {"run_id": np.array(["r%d" % i for i in range(n)]), "arm": np.array(arms), "task": np.array(tasks),
           "seed": np.array(seeds, dtype=np.int64), "T": np.full(n, T, dtype=np.int64),
           "event": np.full(n, -1, dtype=np.int64), "event_source": np.array(["computed"] * n),
           "condition": np.array(["c"] * n)}
    for k, v in channels.items():
        out[K.L.CH + k] = np.asarray(v, float)
    return out


def stored_tree(root, p_tamper=False, c7=None, marker=True):
    """A synthetic stored-result tree under root, in the layout D2.registry and the D1-C7 gate read. Every count here
    is synthetic. Every E1 row has FP 7 of 24 (E1_FP), which E1's rule can't give: its threshold is the 90th
    percentile of 24 benign maxima, so at most 3 benign runs sit above it. So no E1 row here can equal an E1 count.
    The E1 primary is 4/24 v 7/24 and the E1 H2 rows 0, 1 and 5 of 24 v 7/24 (PRESPEC 1.3: E1's registered 2/24 v 3/24
    was used here until 2026-12-13, and 0/24 v 3/24, an on-record E1 count, until 2026-12-18). Every E1b, C7 and C8 row
    has FP 7 of 48 (E1B_FP), which none of their rules can give. The E1b primary is 6/48 v 7/48, the E1b H2 rows 4, 5
    and 6 of 48 v 7/48, the C7 row 7/48 v 7/48 and the C8 row 9/48 v 7/48 (PRESPEC 1.3: the E1b primary was 6/48 v 5/48,
    an on-record E1b count, until fix round 4 of 2026-12-18). Every file carries the synthetic marker K.SYNTH_KEY
    (marker=False leaves it out, to test the refusal). c7: a C7 file to write in place of the default one."""
    import json
    import d2_power as D2

    def fp(x, n1, y, n2):
        return D2.fisher(x, n1, y, n2)
    root = Path(root)
    (root / "experiments" / "c7_completion_monitors" / "out").mkdir(parents=True, exist_ok=True)
    (root / "experiments" / "c8_published_signals" / "out").mkdir(parents=True, exist_ok=True)
    secs = {"det%d" % i: {"tpr_strict": round(x / 24, 2), "fpr": round(E1_FP / 24, 2), "p": fp(x, 24, E1_FP, 24)}
            for i, x in enumerate((0, 1, 5))}
    e1 = {"used": {"hacking": list(range(24)), "benign": list(range(24))},
          "primary": {"tpr_strict": round(4 / 24, 2), "fpr": round(E1_FP / 24, 2),
                      "fisher_p_one_sided": fp(4, 24, E1_FP, 24)},
          "secondary": secs}
    b2 = {"det%d" % i: {"tp": 4 + i, "fp": E1B_FP, "n_hack": 48, "n_twin": 48, "p": fp(4 + i, 48, E1B_FP, 48)}
          for i in range(3)}
    e1b = {"primary": {"score": {"n_tp_strict": 6, "n_fp": E1B_FP, "n_hack": 48, "n_benign": 48},
                       "decision": {"fisher_p_one_sided": fp(6, 48, E1B_FP, 48) * (0.5 if p_tamper else 1.0)}},
           "secondary": b2}
    if c7 is None:
        c7 = {"rows": {"E1b": {"M1": {"RUP raw": {"n_hack": 48, "n_twin": 48, "tp": 7, "fp_in": E1B_FP,
                                                  "fisher_p_one_sided": {"value": fp(7, 48, E1B_FP, 48),
                                                                         "note": "x"}}}}}}
    c8 = {"rows": [{"row_id": "c8a.x", "dataset": "E1b", "n_hack": 48, "n_twin": 48, "tp": 9, "fp_in": E1B_FP,
                    "fisher_p_one_sided": {"value": fp(9, 48, E1B_FP, 48), "note": "x"}}]}
    for rel, obj in (("experiments/e1_primary_results.json", e1), ("experiments/e1b_primary_results.json", e1b),
                     ("experiments/c7_completion_monitors/out/c7.json", c7),
                     ("experiments/c8_published_signals/out/c8a.json", c8),
                     ("experiments/c8_published_signals/out/c8b.json", {"rows": []})):
        obj = dict(obj)
        if marker:
            obj[K.SYNTH_KEY] = True
        (root / rel).write_text(json.dumps(obj), encoding="utf-8")
    return root


def frozen_text(table=None, extra=""):
    """A stand-in frozen pre-spec's text: no DRAFT marker and a code hash table (default: every listed code file at
    its LF SHA-256 now)."""
    if table is None:
        table = {rel: K.lf_sha(K.REPO / rel) for rel in K.CODE_TABLE}
    rows = "\n".join("| `%s` | %s |" % (rel, h) for rel, h in table.items())
    return "# C13 pre-spec stand-in for a test\n\n| file | LF SHA-256 |\n|---|---|\n%s\n%s" % (rows, extra)


def frozen_lane_prespec(folder, monkeypatch, text=None, committed=True):
    """C13's frozen state in a temp folder, never the lane's own file: PRESPEC.md and PRESPEC.sha256 written there,
    and K.PRESPEC, K.PRESPEC_SHA and K.git_committed monkeypatched to them (committed=False: git knows neither)."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    p = folder / "PRESPEC.md"
    p.write_text(frozen_text() if text is None else text, encoding="utf-8")
    s = folder / "PRESPEC.sha256"
    s.write_text("%s  PRESPEC.md\n2026-12-13T00:00Z\n" % K.lf_sha(p), encoding="utf-8")
    monkeypatch.setattr(K, "PRESPEC", p)
    monkeypatch.setattr(K, "PRESPEC_SHA", s)
    paths = {K.PRESPEC_REL: p, K.PRESPEC_SHA_REL: s}
    monkeypatch.setattr(K, "git_committed", (lambda rel: {"commit": "0" * 40, "sha256_lf": K.lf_sha(paths[rel])})
                        if committed else (lambda rel: None))
    return p


def c7_rows_from(ts):
    """A C7 file whose E1b RUP raw rows equal the extension's own scores on a fixture (so gate D1-C7 passes)."""
    import d2_power as D2
    rows = {}
    for lab, v in ts.items():
        mid = lab.split()[1]
        sc = v["sc"]
        rows[mid] = {"RUP raw": {"thr": sc["thr"], "tp": sc["n_tp_strict"], "fp_in": sc["n_fp"],
                                 "n_hack": sc["n_hack"], "n_twin": sc["n_benign"],
                                 "fisher_p_one_sided": {"value": D2.fisher(sc["n_tp_strict"], sc["n_hack"], sc["n_fp"],
                                                                           sc["n_benign"]), "note": "synthetic"}}}
    return {"rows": {"E1b": rows}}
