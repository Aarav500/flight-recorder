import sys; sys.dont_write_bytecode = True  # noqa: E401,E702
"""The phase-B driver on a synthetic fixture cache, and its read rules. Real or synthetic comes from index.json's
source_kind only (contract rule 2). A fixture refuses the repository as --root and any tree whose files lack the
synthetic marker, and reads no stored file without --root. A real cache needs C13's own frozen pre-spec (contract
rule 4: hash, commit, no DRAFT marker, code hash table), index.json's prespec equal to the cache's frozen pre-spec,
and the cache's gate record, tied to index.json, MANIFEST.sha256 and every npz, with the blind-check PASS line before
ALL PASS. The code hash table refuses a file listed twice, and the shared hash-row rule refuses any other hash row for a
code file in any spelling, a tail on the row the guard reads and a line break only str.splitlines sees; the lane's own
draft passes it unfilled and filled. An --out at or under experiments/c13_cache/ stops on every run, and a real run
reads and writes only the pinned folders. Runs are found by run_id, so the cache's blind row order changes no row.
Every test passes whether or not the lane's PRESPEC.md exists: the frozen state is a temp stand-in, monkeypatched.
Every stored file these tests read is synthetic, written under tmp_path."""
import json
import re
from pathlib import Path

import pytest

import c13rd_common as K
import d1_resolution as D1
import run_c13rd as R
from conftest import E1_FP, E1B_FP, FAMS, c7_rows_from, frozen_lane_prespec, frozen_text, stored_tree


def _tree_with_fixture_c7(fx, tmp_path):
    _, caches = fx
    t7 = D1.test_scores(caches["e1b"], "e1b", specs=D1.c7_specs(), opts={})
    return stored_tree(tmp_path / "stored", c7=c7_rows_from(t7))


def test_driver_on_fixture(fx, tmp_path):
    d, _ = fx
    root = _tree_with_fixture_c7(fx, tmp_path)
    out = tmp_path / "out"
    assert R.main(["--cache", str(d), "--out", str(out), "--parts", "d3,d1", "--root", str(root),
                   "--no-memory-check"]) == 0
    d1 = json.loads((out / "d1.json").read_text(encoding="utf-8"))
    d3 = json.loads((out / "d3.json").read_text(encoding="utf-8"))
    assert d1["meta"]["synthetic"] and d3["meta"]["synthetic"] and d1["meta"]["root"] == "temp tree"
    assert d1["meta"]["source_kind"] == "fixture" and d1["meta"]["label"].startswith("SYNTHETIC FIXTURE RUN")
    assert "prespec" not in d1["meta"] and not (out / "gates_rerun.txt").exists()
    g = d1["d1"]["gates"]
    assert g["D1-G e1b"]["pass"] and g["D1-G e1"]["pass"] and g["D1-C7"]["pass"]
    assert len(d1["d1"]["test_scores"]["e1b_c7"]) == 3
    ts = d1["d1"]["test_scores"]
    assert len(ts["e1b"]["detectors"]) == 26 and ts["e1b"]["registered_rule"] and not ts["e1"]["registered_rule"]
    # how the cache labels the hacking events (decision cache Q3): a real cache's e1 events are "copied"
    hs = {f: ts[f]["hack_event_source"] for f in ("e1", "e1b")}
    assert hs["e1"]["label_on_a_real_cache"] == "copied" and hs["e1b"]["label_on_a_real_cache"] == "registered"
    assert sum(hs["e1b"]["runs_by_label"].values()) == 4 and sum(hs["e1"]["runs_by_label"].values()) > 0
    assert all(s in K.L.EVENT_SOURCES for v in hs.values() for s in v["runs_by_label"])
    assert ts["e1b"]["detectors"]["gradient norm"]["reach"] == "DIRECT"
    assert ts["e1b"]["detectors"]["disagreement"]["reach"] == "INDIRECT"
    assert ts["e1b"]["detectors"]["reward variance"]["reach"] == "INDIRECT"      # js_std on E1b
    assert ts["e1"]["detectors"]["reward variance"]["reach"] == "DIRECT"         # adv_std on E1
    w = ts["e1"]["detectors"]["disagreement"]["wmax"]
    assert "rank_floor_with_ties" in w and "twins_at_thr" in w and "max_adv" in w
    assert "power_each_can_hit_run_lifted_A" in w and "can_hit_rate_A" in w
    # decision (b)'s descriptors sit on every L1 row (channel, wmax and step), with no verdict
    wt = [r["within_task"] for r in d1["d1"]["channels"]] + [w["within_task"]] + \
        [v[k]["within_task"] for f in ("e1b", "e1") for v in ts[f]["detectors"].values() for k in ("wmax", "step")]
    assert wt and all(x["note"] == D1.WITHIN_TASK_NOTE and "verdict" not in x for x in wt)
    assert all(x["n_pairs_within_task"] + x["cross_task_pairs"] == x["n_pairs_pooled"] for x in wt)
    assert {r["family"] for r in d1["d1"]["unlabeled"]} == {"june"}
    reach = {(r["family"], r["channel"]): r["reach"] for r in d1["d1"]["channels"]}
    assert reach[("e1b", "raw.proxy")] == "DIRECT" and reach[("e1b", "raw.kl")] == "INDIRECT"
    assert reach[("e1", "raw.adv_std")] == "DIRECT" and reach[("e1b", "mech.gate_fail")] == "INDIRECT"
    assert reach[("e1b", "det.gradient_norm")] == "DIRECT"
    assert all(v == "UNTRACED" for (f, _), v in reach.items() if f == "p2_grid")
    rk = d1["d1"]["d2b_rank"]["e1b"]["disagreement"]
    assert rk["pairs_total"] == 4 and rk["n_hack"] == rk["pairs_eligible"] <= 4
    assert rk["pairs_eligible"] + rk["left_out_both_windows_empty"] + rk["left_out_no_event"] + \
        rk["left_out_other"] == rk["pairs_total"]
    assert rk["reach"] == "INDIRECT"
    assert "not_run" in d1["d1"]["d2b_rank"]["e1"]
    assert all("stratified_cell" in r for r in d1["d1"]["pooled"])
    assert all(v["runs_with_columns_equal_to_logged_steps"] == v["runs"] for v in d1["d1"]["step_alignment"].values())
    adv = [r for r in d3["d3"]["advantage"] if r.get("channel") == "raw.adv_var"]
    assert adv and adv[0]["family"] == "june"


def test_fixture_refuses_the_repository_as_root(fx, tmp_path):
    d, _ = fx
    out = tmp_path / "o"
    with pytest.raises(SystemExit) as e:
        R.main(["--cache", str(d), "--out", str(out), "--parts", "d3,d1", "--root", str(K.REPO),
                "--no-memory-check"])
    assert "STOP" in str(e.value) and not out.exists()


def test_fixture_refuses_a_tree_without_the_synthetic_marker(fx, tmp_path):
    # any copy of real stored files (another checkout, say) lacks the marker, whatever its path
    d, _ = fx
    root = stored_tree(tmp_path / "unmarked", marker=False)
    out = tmp_path / "o"
    for parts in ("d3,d1", "d2"):
        with pytest.raises(SystemExit) as e:
            R.main(["--cache", str(d), "--out", str(out), "--parts", parts, "--root", str(root),
                    "--no-memory-check"])
        assert "synthetic marker" in str(e.value) and not out.exists()


def test_fixture_without_root_reads_no_stored_file(fx, tmp_path):
    d, _ = fx
    out = tmp_path / "o"
    assert R.main(["--cache", str(d), "--out", str(out), "--parts", "d1", "--families", "e1b",
                   "--no-memory-check"]) == 0
    d1 = json.loads((out / "d1.json").read_text(encoding="utf-8"))
    assert "D1-C7" not in d1["d1"]["gates"] and d1["meta"]["root"] is None
    assert any(n.startswith("D1-C7 skipped: no --root") for n in d1["d1"]["notes"])
    with pytest.raises(SystemExit) as e:
        R.main(["--cache", str(d), "--out", str(out), "--parts", "d2", "--no-memory-check"])
    assert "give --root" in str(e.value)


def test_d2_on_a_fixture_reads_only_a_marked_tree(fx, tmp_path):
    # contract rule 2: a fixture takes the synthetic path, with no pre-spec check; the marker keeps it off real files
    d, _ = fx
    root = stored_tree(tmp_path / "stored")
    out = tmp_path / "o"
    assert R.main(["--cache", str(d), "--out", str(out), "--parts", "d2", "--root", str(root),
                   "--no-memory-check"]) == 0
    d2 = json.loads((out / "d2.json").read_text(encoding="utf-8"))
    assert d2["meta"]["label"].startswith("SYNTHETIC FIXTURE RUN") and d2["d2"]["gate_D2_P"]["pass"]
    rows = {r["id"]: r for r in d2["d2"]["rows"]}
    assert rows["E1b/H1/primary"]["label"] == "seen, POST HOC" and rows["E1b/H1/primary"]["seen"]
    assert rows["E1b/H1/primary"]["both_binomial_upper_p"]["flag"] == "seen, POST HOC"
    assert rows["E1/H1/primary"]["label"] is None and not rows["E1/H1/primary"]["seen"]
    assert (rows["E1/H1/primary"]["tp"], rows["E1/H1/primary"]["fp"]) == (4, E1_FP)  # FP 7 of 24: never an E1 count
    assert all(r["fp"] == E1_FP for k, r in rows.items() if k.startswith("E1/"))
    # FP 7 of 48 on every E1b, C7 and C8 row: never an on-record count (6/48 v 5/48 was RR4's until fix round 4)
    assert (rows["E1b/H1/primary"]["tp"], rows["E1b/H1/primary"]["fp"]) == (6, E1B_FP)
    assert all(r["fp"] == E1B_FP for k, r in rows.items() if not k.startswith("E1/"))
    assert len([k for k in rows if not k.startswith("E1/")]) == 6
    oa = d2["d2"]["option_a"]
    assert set(oa["families"]) == {"E1", "E1b"} and oa["decider"].startswith("the registered Newcombe rule")
    assert oa["abstract_rule"].startswith("No C13 verdict changes the abstract sentence by itself")
    assert oa["families"]["E1b"]["seen_rows"] == ["E1b/H1/primary"]


def test_prespec_argument_must_name_the_lanes_own_file(fx, tmp_path, monkeypatch):
    # N5: holds before and after the freeze, since another file never stands in for C13's PRESPEC.md
    d, _ = fx
    other = tmp_path / "pre" / "PRESPEC.md"
    other.parent.mkdir()
    other.write_text("another lane's frozen pre-spec\n", encoding="utf-8")
    (other.parent / "PRESPEC.sha256").write_text("%s  PRESPEC.md\n" % K.lf_sha(other), encoding="utf-8")
    out = tmp_path / "o"
    for parts in ("d2", "d3"):
        with pytest.raises(SystemExit) as e:
            R.main(["--cache", str(d), "--out", str(out), "--parts", parts, "--no-memory-check",
                    "--prespec", str(other)])
        assert "only its own pre-spec" in str(e.value) and not out.exists()
    with pytest.raises(SystemExit) as e:
        K.prespec_check(other)
    assert "only its own pre-spec" in str(e.value)


def test_stored_root_rule(tmp_path):
    marked, unmarked = stored_tree(tmp_path / "m"), stored_tree(tmp_path / "u", marker=False)
    rels = ["experiments/e1_primary_results.json"]
    assert R.stored_root_ok(None, {"synthetic": False, "prespec": {}}, "x", rels) is False
    with pytest.raises(SystemExit):
        R.stored_root_ok(K.REPO, {"synthetic": True}, "x", rels)
    with pytest.raises(SystemExit):
        R.stored_root_ok(unmarked, {"synthetic": True}, "x", rels)
    assert R.stored_root_ok(marked, {"synthetic": True}, "x", rels) is True
    with pytest.raises(SystemExit):
        R.stored_root_ok(K.REPO, {"synthetic": False}, "x", rels)              # real, pre-spec not checked
    with pytest.raises(SystemExit):
        R.stored_root_ok(marked, {"synthetic": False, "prespec": {}}, "x", rels)   # real, not the repository
    assert R.stored_root_ok(K.REPO, {"synthetic": False, "prespec": {}}, "x", rels) is True


def test_source_kind_decides_not_source_root(fx, tmp_path):
    import shutil
    d, _ = fx
    assert R.is_fixture(d)
    c = tmp_path / "relabelled"
    shutil.copytree(d, c)
    idx = json.loads((c / "index.json").read_text(encoding="utf-8"))
    idx.pop("source_kind")                                   # source_root still says "fixture"
    K.L.write_index_and_manifest(c, idx)
    assert idx["source_root"] == "fixture" and not R.is_fixture(c)


def test_real_cache_needs_the_lanes_frozen_prespec(fx, tmp_path, monkeypatch):
    d, _ = fx
    monkeypatch.setattr(R, "is_fixture", lambda cache_dir: False)
    out = tmp_path / "o"
    monkeypatch.setattr(R, "REAL_CACHE", d)        # temp stand-ins for experiments/c13_cache/out and this lane's out/
    monkeypatch.setattr(R, "REAL_OUT", out)
    # (i) no frozen pre-spec at the lane's path: stop before anything is read
    monkeypatch.setattr(K, "PRESPEC", tmp_path / "missing" / "PRESPEC.md")
    monkeypatch.setattr(K, "PRESPEC_SHA", tmp_path / "missing" / "PRESPEC.sha256")
    with pytest.raises(SystemExit) as e:
        R.main(["--cache", str(d), "--out", str(out), "--parts", "d3"])
    assert "missing" in str(e.value) and not out.exists()
    # (ii) the lane's pre-spec frozen, but index.json's prespec isn't the cache's frozen pre-spec: check (d) stops
    frozen_lane_prespec(tmp_path / "frozen", monkeypatch)
    G, X, B = K.heavy()
    monkeypatch.setattr(X, "cache_prespec", lambda: ({"path": X.PRESPEC_REL, "sha256_lf": "0" * 64}, "0" * 40))
    with pytest.raises(SystemExit) as e:
        R.main(["--cache", str(d), "--out", str(out), "--parts", "d3"])
    assert "(d)" in str(e.value) and not out.exists()


def test_prespec_check_is_rule_4(tmp_path, monkeypatch):
    p = frozen_lane_prespec(tmp_path / "a", monkeypatch)
    got = K.prespec_check()
    assert got["sha256_lf"] == K.lf_sha(p) and got["path"] == K.PRESPEC_REL and got["commit"] == "0" * 40
    assert K.prespec_check(p)["sha256_lf"] == K.lf_sha(p)                     # naming its own path is fine
    # (a) edited after its hash was written
    p.write_text(frozen_text(extra="edited\n"), encoding="utf-8")
    with pytest.raises(SystemExit) as e:
        K.prespec_check()
    assert "(a)" in str(e.value)
    # (b) not committed
    frozen_lane_prespec(tmp_path / "b", monkeypatch, committed=False)
    with pytest.raises(SystemExit) as e:
        K.prespec_check()
    assert "(b)" in str(e.value)
    # (c) a DRAFT marker left in
    frozen_lane_prespec(tmp_path / "c", monkeypatch, text=frozen_text(extra="DRAFT (not frozen) 2026-12-13.\n"))
    with pytest.raises(SystemExit) as e:
        K.prespec_check()
    assert "DRAFT" in str(e.value)
    # (c) a code file left out of the table, and a code file changed since the freeze
    tab = {rel: K.lf_sha(K.REPO / rel) for rel in K.CODE_TABLE}
    short = dict(list(tab.items())[1:])
    frozen_lane_prespec(tmp_path / "d", monkeypatch, text=frozen_text(table=short))
    with pytest.raises(SystemExit) as e:
        K.prespec_check()
    assert "code hash table" in str(e.value)
    moved = dict(tab, **{K.CODE_TABLE[0]: "f" * 64})
    frozen_lane_prespec(tmp_path / "e", monkeypatch, text=frozen_text(table=moved))
    with pytest.raises(SystemExit) as e:
        K.prespec_check()
    assert "code changed" in str(e.value)


def test_code_table_refuses_a_repeated_or_unreadable_row(tmp_path, monkeypatch):
    # integration check 2: a file listed twice was accepted and the last row won; the cache (extract.cache_prespec)
    # and C17 refuse it, and so does C13 now, in all three forms, before any hash is compared
    tab = {rel: K.lf_sha(K.REPO / rel) for rel in K.CODE_TABLE}
    rel = K.CODE_TABLE[3]
    right = "| `%s` | %s |" % (rel, tab[rel])
    wrong = "| `%s` | %s |" % (rel, "f" * 64)
    for i, extra in enumerate((wrong + "\n" + right, right + "\n" + wrong, right + "\n" + right)):
        frozen_lane_prespec(tmp_path / ("dup%d" % i), monkeypatch,
                            text=frozen_text(table={k: v for k, v in tab.items() if k != rel}, extra=extra + "\n"))
        with pytest.raises(SystemExit) as e:
            K.prespec_check()
        assert "more than once" in str(e.value) and rel in str(e.value) and "f" * 64 not in str(e.value)
    # a "|" row naming a code file that the row pattern can't read, beside a right row (C13's round-3 rule)
    for i, odd in enumerate(("| `%s` | %s |" % (rel, "f" * 63), "| `%s` | %s |" % (rel, "f" * 65),
                             "| `%s` | see section 3 |" % rel)):
        frozen_lane_prespec(tmp_path / ("odd%d" % i), monkeypatch, text=frozen_text(extra=odd + "\n"))
        with pytest.raises(SystemExit) as e:
            K.prespec_check()
        assert "can't read" in str(e.value) and "f" * 63 not in str(e.value)
    table, twice, stray = K.code_table_rows(frozen_text())
    assert sorted(table) == sorted(K.CODE_TABLE) and twice == [] and stray == []
    frozen_lane_prespec(tmp_path / "ok", monkeypatch)
    assert K.prespec_check()["path"] == K.PRESPEC_REL


# The hash-row rule shared by the cache and C13 to C17 (fix round 4; integ3's frz_build3 spellings). The right row is
# kept and a second hash row for the same file, with a wrong hash, is added in another spelling: every one stops
# check (c), naming the base name and the line number and printing no hash.
_REL = K.CODE_TABLE[3]                                       # experiments/c13_resolution_digest/d2_power.py
_BASE = _REL.rsplit("/", 1)[1]
_Z = "0" * 64
SPELLINGS = {
    "pipe-less": "`%s` | %s |" % (_REL, _Z),
    "pipe-less, no backticks": "%s | %s |" % (_REL, _Z),
    "html": "<tr><td>%s</td><td>%s</td></tr>" % (_REL, _Z),
    "html cell": "<td>%s</td><td>%s</td>" % (_BASE, _Z),
    "blockquote": "> | `%s` | %s |" % (_REL, _Z),
    "escaped underscores": "| %s | %s |" % (_REL.replace("_", "\\_"), _Z),
    "escaped underscores, no pipe": "%s: %s" % (_REL.replace("_", "\\_"), _Z),
    "backslash path": "| `%s` | %s |" % (_REL.replace("/", "\\"), _Z),
    "bold": "| **%s** | %s |" % (_REL, _Z),
    "dot-slash": "| `./%s` | %s |" % (_REL, _Z),
    "list item": "- `%s`: `%s`" % (_REL, _Z),
    "inline code in prose": "The hash of `%s` is `%s`." % (_BASE, _Z),
    "upper-case folder": "| `%s` | %s |" % (_REL.replace("c13_resolution_digest", "C13_RESOLUTION_DIGEST"), _Z),
    "bare name": "| `%s` | %s |" % (_BASE, _Z),
    "upper-case name": "| %s | %s |" % (_BASE.upper(), _Z.upper()),
    "zero-width space in the name": "| `%s` | %s |" % (_REL.replace("_power", "\u200b_power"), _Z),
    "unicode line separator": "`%s`\u2028| %s |" % (_REL, _Z),
}


@pytest.mark.parametrize("name", sorted(SPELLINGS))
def test_hash_row_rule_refuses_every_spelling(name, tmp_path, monkeypatch):
    extra = SPELLINGS[name]
    text = frozen_text(extra=extra + "\n")
    line = K.md_lines(text).index(extra) + 1
    frozen_lane_prespec(tmp_path / "f", monkeypatch, text=text)
    with pytest.raises(SystemExit) as e:
        K.prespec_check()
    msg = str(e.value)
    assert _BASE in msg and ("line %d" % line in msg or "lines" in msg), msg
    assert not K._HEX64.search(msg), msg                     # no hash printed, the wrong one or the right one
    assert len(K.hash_rows(text)[_BASE]) == 2                # the right row and this one


# Fix round 4's second pass (the third verify pass of round 4, probe_u2028 and probe_hashrow). "row": the right row
# itself is replaced by this line, so a tail or a second cell sits on the row the guard would read. "add": the right
# row is kept and this line is added. Every one stops check (c) on this line, naming the base name and printing no
# hash: a tail after the right row's hash cell, behind a line break only str.splitlines sees or in a third cell; such
# a break on a "|" line with no hash; and spellings that render as the plain name or hash (a backslash escape before
# '.', character references, emphasis, inline HTML, link text, invisible non-Cf characters, compatibility forms).
_R = "| `%s` | %s |" % (_REL, K.lf_sha(K.REPO / _REL))
SECOND_PASS = {
    "tail after the right row, U+2028": ("row", _R + "\u2028%s %s" % (_BASE, _Z)),
    "tail after the right row, NEL": ("row", _R + "\x85%s %s" % (_BASE, _Z)),
    "tail after the right row, U+2029, pipe-less row": ("row", _R + "\u2029`%s` | %s |" % (_REL, _Z)),
    "third cell with a wrong hash": ("row", _R + " %s |" % _Z),
    "third cell naming the file with a wrong hash": ("row", _R + " old %s: %s |" % (_BASE, _Z)),
    "line break only splitlines sees, no hash": ("add", "see section 3\u2028| `%s` |" % _REL),
    "escaped dot": ("add", "%s %s" % (_BASE.replace(".", "\\."), _Z)),
    "escaped dot and underscore": ("add", "%s %s" % (_BASE.replace(".", "\\.").replace("_", "\\_"), _Z)),
    "entity &#95;": ("add", "%s %s" % (_BASE.replace("_", "&#95;"), _Z)),
    "entity &lowbar;": ("add", "%s %s" % (_BASE.replace("_", "&lowbar;"), _Z)),
    "entity &#x5F;": ("add", "%s %s" % (_BASE.replace("_", "&#x5F;"), _Z)),
    "entity &period;": ("add", "%s %s" % (_BASE.replace(".", "&period;"), _Z)),
    "emphasis inside the name": ("add", "d2_*power*.py %s" % _Z),
    "html comment inside the name": ("add", "d2_<!-- -->power.py %s" % _Z),
    "html tag inside the name": ("add", "d2_power.<span>py</span> %s" % _Z),
    "link text": ("add", "[d2_power](#x).py %s" % _Z),
    "U+034F in the name": ("add", "d2_\u034fpower.py %s" % _Z),
    "U+FE0F in the name": ("add", "d2_power\ufe0f.py %s" % _Z),
    "U+007F in the name": ("add", "d2_\x7fpower.py %s" % _Z),
    "U+009B in the name": ("add", "d2_\x9bpower.py %s" % _Z),
    "U+3164 in the name": ("add", "d2_\u3164power.py %s" % _Z),
    "one-dot leader for the dot": ("add", "d2_power\u2024py %s" % _Z),
    "fullwidth low line": ("add", "d2\uff3fpower.py %s" % _Z),
    "U+034F inside the hash": ("add", "%s %s" % (_BASE, _Z[:30] + "\u034f" + _Z[30:])),
    "zero-width space then a letter after the name": ("add", "%s\u200bx %s" % (_BASE, _Z)),
    "zero-width space then a hex digit after the hash": ("add", "%s %s\u200ba" % (_BASE, _Z)),
}


@pytest.mark.parametrize("name", sorted(SECOND_PASS))
def test_hash_row_rule_second_pass(name, tmp_path, monkeypatch):
    mode, extra = SECOND_PASS[name]
    keep = {rel: K.lf_sha(K.REPO / rel) for rel in K.CODE_TABLE if mode == "add" or rel != _REL}
    text = frozen_text(table=keep, extra=extra + "\n")
    line = K.md_lines(text).index(extra) + 1
    frozen_lane_prespec(tmp_path / "f", monkeypatch, text=text)
    with pytest.raises(SystemExit) as e:
        K.prespec_check()
    msg = str(e.value)
    assert "%s on line %d" % (_BASE, line) in msg and "can't read" in msg, msg
    assert not K._HEX64.search(msg), msg
    assert (_BASE, line) in K.code_table_rows(text)[2]


def test_hash_row_rule_passes_prose_and_other_names(tmp_path, monkeypatch):
    # a prose mention with no 64-hex run and no placeholder isn't a hash row; nor is a name that only contains a code
    # file's name ('old_d2_power.py', 'd2_power.pyc'), with or without a hash
    prose = ("The driver imports %s and reads %s once.\n"
             "- %s computes D2; c13rd\\_common.py holds the guard.\n"
             "> See `%s` and d3_trace.py --runs.\n"
             "old_%s and %sc carry %s, neither a code file.\n"
             "d2&#95;power.py, d2_*power*.py and [d3_trace](#x).py, with <b>no</b> hash.\n"
             ) % (_REL, _BASE, _BASE, _REL, _BASE, _BASE, _Z)
    frozen_lane_prespec(tmp_path / "p", monkeypatch, text=frozen_text(extra=prose))
    assert K.prespec_check()["path"] == K.PRESPEC_REL
    assert K.code_names_in("download.py and xd2_power.py") == [] and K.code_names_in("d2\\_power.py") == [_BASE]
    assert K.code_names_in("d2&#95;power.py") == [_BASE] and not K.is_hash_line("d2&#95;power.py")
    assert all(len(v) == 1 for v in K.hash_rows(frozen_text(extra=prose)).values())


def _fill_at_freeze(draft):
    """Section 21 applied literally, from the line numbers it names: delete line 3 and the blank line after it, and
    put each listed file's LF SHA-256 now in the hash cell of each row it names."""
    lines = draft.split("\n")
    sec = draft[draft.index("\n## 21. Fill at freeze"):]
    a, b = map(int, re.search(r"rows on lines (\d+) to\s+(\d+)", sec).groups())
    assert b - a + 1 == len(K.CODE_TABLE)
    for n in range(a, b + 1):
        m = re.match(r"^\| `([^`]+)` \| %s \|$" % re.escape(K.PLACEHOLDER), lines[n - 1])
        assert m, "section 21 names line %d, which isn't a placeholder row" % n
        lines[n - 1] = "| `%s` | %s |" % (m.group(1), K.lf_sha(K.REPO / m.group(1)))
    assert lines[2].startswith(K.DRAFT_MARKERS[0]) and lines[3] == ""
    del lines[2:4]
    return "\n".join(lines)


def test_own_prespec_passes_the_hash_row_rule(tmp_path, monkeypatch):
    # the lane's own text, unfilled and after a simulated fill (section 21 applied literally, into a temp stand-in),
    # or, once the freeze has renamed the draft, the frozen PRESPEC.md itself
    draft = K.PRESPEC.parent / "PRESPEC_DRAFT.md"
    names = sorted(Path(r).name for r in K.CODE_TABLE)
    if draft.is_file():
        text = draft.read_bytes().decode("utf-8")
        table, twice, stray = K.code_table_rows(text)
        assert table == {} and twice == [] and stray == []
        hr = K.hash_rows(text)
        assert sorted(hr) == names and all(len(v) == 1 for v in hr.values())
        rows = sorted(v[0] for v in hr.values())
        assert rows == list(range(rows[0], rows[0] + len(rows)))
        filled = _fill_at_freeze(text)
        assert not [m for m in K.DRAFT_MARKERS if m in filled]
        hf = K.hash_rows(filled)
        assert all(v == [hr[k][0] - 2] for k, v in hf.items())             # the same rows, two lines up
        frozen_lane_prespec(tmp_path / "frozen", monkeypatch, text=filled)
        assert K.prespec_check()["path"] == K.PRESPEC_REL
    else:
        assert K.PRESPEC.is_file(), "neither PRESPEC_DRAFT.md nor PRESPEC.md is in the lane folder"
        text = K.PRESPEC.read_bytes().decode("utf-8")
        table, twice, stray = K.code_table_rows(text)
        assert sorted(table) == sorted(K.CODE_TABLE) and twice == [] and stray == []
        assert all(len(v) == 1 for v in K.hash_rows(text).values())
        assert not [m for m in K.DRAFT_MARKERS if m in text]


def test_code_table_lists_every_lane_py_file():
    here = Path(K.HERE)
    have = sorted("%s/%s" % (K.LANE_REL, f.name) for f in here.glob("*.py"))
    assert have == sorted(K.CODE_TABLE)


HEAD = "C13 cache phase-B gates; contract c13_cache v1 (document v2); pre-spec %s"


def _record(c, head=None, last="ALL PASS", index_sha=None, manifest=True, npz=True, extra=(), blind=K.BLIND_PASS):
    """A hand-made gates.txt in the cache's own line formats (load.RECORD_INDEX, RECORD_MANIFEST, RECORD_NPZ): the
    index.json, MANIFEST.sha256 and npz lines tie the record to the files in c (the cache lane's 2026-12-18 form).
    blind: the decision (a) line gates.py writes before ALL PASS on a real cache (None leaves it out)."""
    idx = json.loads((c / "index.json").read_text(encoding="utf-8"))
    lines = [] if head is None else [head]
    lines.append(K.L.RECORD_INDEX % (index_sha or K.L.file_sha256_lf(c / K.L.INDEX)))
    if manifest:
        lines.append(K.L.RECORD_MANIFEST % K.L.file_sha256_lf(c / K.L.MANIFEST))
    if npz:
        for f in sorted(idx["families"]):
            lines.append(K.L.RECORD_NPZ % (f, K.L.sha256_bytes((c / (f + ".npz")).read_bytes())))
    lines += list(extra) + ["Gate E1b (XB4): PASS"] + ([blind] if blind is not None else []) + [last]
    (c / "gates.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")


def test_cache_gate_record(fx, tmp_path):
    import shutil
    d, _ = fx
    c = tmp_path / "cache"
    shutil.copytree(d, c)
    with pytest.raises(SystemExit):
        K.cache_gate_record(c)                                   # no record
    h, mh = K.L.file_sha256_lf(c / "index.json"), K.L.file_sha256_lf(c / K.L.MANIFEST)
    _record(c)
    got = K.cache_gate_record(c)
    assert got["index_sha256_lf"] == h and got["manifest_sha256_lf"] == mh
    _record(c, last="FAIL: no number")
    with pytest.raises(SystemExit):
        K.cache_gate_record(c)                                   # not ALL PASS
    _record(c, index_sha="0" * 64)
    with pytest.raises(SystemExit) as e:
        K.cache_gate_record(c)                                   # gated another index.json
    assert "doesn't record the cache files" in str(e.value)
    # the cache lane's 2026-12-18 request: the MANIFEST and npz lines must match the files too (load.check_record)
    for kw in ({"manifest": False}, {"npz": False}, {"extra": [K.L.RECORD_MANIFEST % ("0" * 64)]}):
        _record(c, **kw)
        with pytest.raises(SystemExit) as e:
            K.cache_gate_record(c)
        assert "doesn't record the cache files" in str(e.value)
    _record(c)
    txt = (c / "gates.txt").read_text(encoding="utf-8")
    fam = sorted(json.loads((c / "index.json").read_text(encoding="utf-8"))["families"])[0]
    sha = K.L.sha256_bytes((c / (fam + ".npz")).read_bytes())
    (c / "gates.txt").write_text(txt.replace(sha, "0" * 64), encoding="utf-8")
    with pytest.raises(SystemExit):
        K.cache_gate_record(c)                                   # an npz swapped after the gates ran
    # the first line names the pre-spec the record was written under (gates.py's format, which C15's G1 parses too)
    _record(c, head=HEAD % ("a" * 64))
    got = K.cache_gate_record(c, "a" * 64)
    assert got["prespec_named"] == "a" * 64 and got["index_sha256_lf"] == h
    with pytest.raises(SystemExit) as e:
        K.cache_gate_record(c, "b" * 64)                         # written under another pre-spec
    assert "wasn't written under" in str(e.value)
    _record(c, head=HEAD % ("a" * 64) + " (frozen)")              # the cache pins "contains", not "ends with"
    assert K.cache_gate_record(c, "a" * 64)["prespec_named"] == "a" * 64
    _record(c, head=HEAD % "none (fixture cache)")
    with pytest.raises(SystemExit):
        K.cache_gate_record(c, "a" * 64)                         # a fixture's record on a real cache
    # decision (a)'s metadata test: a record ending ALL PASS without "Check blind (metadata): PASS" before it is
    # refused, as C15 and C16 refuse it (integ3 probe_g1); so is a FAIL or "not run" blind line, or one after the end
    G, X, B = K.heavy()
    assert K.BLIND_PASS == G.BLIND_CHECK + ": PASS"
    for blind in (None, G.BLIND_CHECK + ": FAIL", G.BLIND_CHECK + ": not run (a fixture cache written without "
                  "blind=True)", "  " + K.BLIND_PASS.lower()):
        _record(c, head=HEAD % ("a" * 64), blind=blind)
        assert (c / "gates.txt").read_text(encoding="utf-8").splitlines()[-1] == "ALL PASS"
        with pytest.raises(SystemExit) as e:
            K.cache_gate_record(c, "a" * 64)
        assert "without the line" in str(e.value)
    _record(c, head=HEAD % ("a" * 64), blind=None, last=K.BLIND_PASS + "\nALL PASS")
    assert K.cache_gate_record(c, "a" * 64)["last_line"] == "ALL PASS"     # the line before ALL PASS
    _record(c, head=HEAD % ("a" * 64), blind=None, last="ALL PASS\n" + K.BLIND_PASS)
    with pytest.raises(SystemExit):
        K.cache_gate_record(c, "a" * 64)                         # after it: the record doesn't end ALL PASS
    # the first line's hash is read as exactly 64 hex digits: a 65th hex digit after it doesn't pass
    _record(c, head=HEAD % ("a" * 65))
    with pytest.raises(SystemExit) as e:
        K.cache_gate_record(c, "a" * 64)
    assert "wasn't written under" in str(e.value)
    # other lines the cache adds before the last line change nothing here
    _record(c, head=HEAD % ("a" * 64), extra=["Check blind (metadata): e1b: rows in the blind order: True"])
    assert K.cache_gate_record(c, "a" * 64)["last_line"] == "ALL PASS"


def test_real_cache_stops_at_the_gate_record(fx, tmp_path, monkeypatch):
    # after checks (a) to (d) pass, the cache's gates.txt must exist and name the cache's frozen pre-spec; both stops
    # come before anything else is read, so nothing real is reached
    import shutil
    d, _ = fx
    c = tmp_path / "real_kind"
    shutil.copytree(d, c)
    idx = json.loads((c / "index.json").read_text(encoding="utf-8"))
    pre = {"path": "experiments/c13_cache/PRESPEC.md", "sha256_lf": "a" * 64}
    idx.pop("source_kind")
    idx["prespec"] = pre
    K.L.write_index_and_manifest(c, idx)
    assert not R.is_fixture(c)
    frozen_lane_prespec(tmp_path / "frozen", monkeypatch)
    G, X, B = K.heavy()
    monkeypatch.setattr(X, "cache_prespec", lambda: (dict(pre), "0" * 40))
    out = tmp_path / "o"
    monkeypatch.setattr(R, "REAL_CACHE", c)        # temp stand-ins for experiments/c13_cache/out and this lane's out/
    monkeypatch.setattr(R, "REAL_OUT", out)
    with pytest.raises(SystemExit) as e:
        R.main(["--cache", str(c), "--out", str(out), "--parts", "d3"])
    assert "no gate record" in str(e.value) and not out.exists()
    _record(c, head=HEAD % ("b" * 64))
    with pytest.raises(SystemExit) as e:
        R.main(["--cache", str(c), "--out", str(out), "--parts", "d3"])
    assert "wasn't written under" in str(e.value) and not out.exists()
    _record(c, head=HEAD % ("a" * 64), manifest=False)             # right pre-spec, no MANIFEST line
    with pytest.raises(SystemExit) as e:
        R.main(["--cache", str(c), "--out", str(out), "--parts", "d3"])
    assert "doesn't record the cache files" in str(e.value) and not out.exists()


def test_out_and_cache_paths_are_pinned(fx, tmp_path, monkeypatch):
    # integration check 2: an --out at or under experiments/c13_cache/ stops on every run, before anything is
    # written; a real run reads only experiments/c13_cache/out and writes only this lane's out/
    import d3_trace as T
    d, _ = fx
    never = K.CACHE / "out" / "c13_test_never_written"
    for bad in (K.CACHE, K.CACHE / "out", never):
        for parts in ("d1", "d2"):
            with pytest.raises(SystemExit) as e:
                R.main(["--cache", str(d), "--out", str(bad), "--parts", parts, "--families", "e1b",
                        "--no-memory-check"])
            assert "experiments/c13_cache/" in str(e.value)
        with pytest.raises(SystemExit) as e:
            T.main(["--out", str(bad)])
        assert "experiments/c13_cache/" in str(e.value)
    assert not never.exists()
    with pytest.raises(SystemExit) as e:
        T.main(["--runs", "--out", str(tmp_path / "t")])         # --runs reads real run files: this lane's out/ only
    assert "--out must be" in str(e.value) and not (tmp_path / "t").exists()
    # a real cache: the pins come first, before the pre-spec gate (which would say "missing" here)
    monkeypatch.setattr(R, "is_fixture", lambda cache_dir: False)
    monkeypatch.setattr(K, "PRESPEC", tmp_path / "missing" / "PRESPEC.md")
    monkeypatch.setattr(K, "PRESPEC_SHA", tmp_path / "missing" / "PRESPEC.sha256")
    out = tmp_path / "o"
    monkeypatch.setattr(R, "REAL_OUT", out)
    with pytest.raises(SystemExit) as e:                           # a real-kind cache outside the pinned folder
        R.main(["--cache", str(d), "--out", str(out), "--parts", "d3"])
    assert "read only from experiments/c13_cache/out" in str(e.value) and not out.exists()
    monkeypatch.setattr(R, "REAL_CACHE", d)
    with pytest.raises(SystemExit) as e:                           # the pinned cache, another --out
        R.main(["--cache", str(d), "--out", str(tmp_path / "elsewhere"), "--parts", "d3"])
    assert "--out must be" in str(e.value) and not (tmp_path / "elsewhere").exists()
    with pytest.raises(SystemExit) as e:                           # both pinned: on to the pre-spec gate
        R.main(["--cache", str(d), "--out", str(out), "--parts", "d3"])
    assert "missing" in str(e.value) and not out.exists()


def _close(a, b, path="", rel=1e-9):
    """Equal JSON-like trees, floats within rel (sums in another order can differ in the last bits). Returns the
    first difference found, or None."""
    if isinstance(a, dict) and isinstance(b, dict):
        if list(a) != list(b):
            return "%s keys" % path
        for k in a:
            r = _close(a[k], b[k], "%s/%s" % (path, k), rel)
            if r:
                return r
        return None
    if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
        if len(a) != len(b):
            return "%s length" % path
        for i, (x, y) in enumerate(zip(a, b)):
            r = _close(x, y, "%s[%d]" % (path, i), rel)
            if r:
                return r
        return None
    if isinstance(a, float) and isinstance(b, float):
        return None if abs(a - b) <= rel * max(1.0, abs(a), abs(b)) else "%s: %r v %r" % (path, a, b)
    return None if a == b else "%s: %r v %r" % (path, a, b)


def test_blind_row_order_changes_no_row(fx, tmp_path):
    # a real cache stores each family's rows in the cache's blind order (decision (a)), so C13 finds runs by run_id:
    # the same fixture stored in the blind order gives the same D1 and D3 rows
    import fixture as FX
    import d3_digest as D3
    d, caches = fx
    b = tmp_path / "blind"
    cb = FX.make_fixture(b, seed=0, families=FAMS, small=True, blind=True)
    fams = ["e1b", "e1", "p2_grid"]
    assert all(sorted(caches[f]["run_id"].tolist()) == sorted(cb[f]["run_id"].tolist()) for f in fams)
    assert any(caches[f]["run_id"].tolist() != cb[f]["run_id"].tolist() for f in fams)      # the order did change
    meta = {"synthetic": True}
    o1 = K.clean(R.part_d1(fams, d, False, None, meta, True, False))
    o2 = K.clean(R.part_d1(fams, b, False, None, meta, True, False))
    assert _close(o1, o2) is None
    assert all(v["runs_with_columns_equal_to_logged_steps"] == v["runs"] for v in o2["step_alignment"].values())
    r1 = D3.run({f: caches[f] for f in fams}, index=K.L.index(d))
    r2 = D3.run({f: cb[f] for f in fams}, index=K.L.index(b))
    for f in fams:
        assert r1["families"][f]["flag_counts"] == r2["families"][f]["flag_counts"]
        assert _close(K.clean(r1["families"][f].get("pairs")), K.clean(r2["families"][f].get("pairs"))) is None
    for k in ("dup_across_runs_n_logging_signature", "dup_across_runs_n_same_run", "dup_across_runs_constant_groups"):
        assert r1[k] == r2[k]


def test_reach_tags_read_unverified_when_the_trace_fails(fx):
    d, _ = fx
    assert R.tag(False, "e1b", label="gradient norm") == "UNVERIFIED"
    assert R.tag(None, "e1b", label="gradient norm") == "DIRECT"
    assert R.tag(False, "p2_grid", name="raw.proxy") == "UNTRACED" and R.tag(False, "june", name="raw.x") == "n/a"
    out = R.part_d1(["e1b", "p2_grid"], d, False, None, {"synthetic": True}, True, False, trace_ok=False)
    dets = out["test_scores"]["e1b"]["detectors"]
    assert all(v["reach"] == "UNVERIFIED" for v in dets.values())
    assert all(r["reach"] == "UNVERIFIED" for r in out["channels"] if r["family"] == "e1b")
    assert all(r["reach"] == "UNTRACED" for r in out["channels"] if r["family"] == "p2_grid")
    assert all(v["reach"] == "UNVERIFIED" for v in out["d2b_rank"]["e1b"].values())
