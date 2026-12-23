"""The riders' neutrality gate (experiments/PAID_BUILD_1218_CONTRACT.md sections 6 and 7.2 item 5; riders/PRESPEC.md
section 5). ASCII only.

    python experiments/e1b_replication/riders/neutrality_gate.py                  # the registered smoke legs
    python experiments/e1b_replication/riders/neutrality_gate.py --fixture=DIR    # a synthetic fixture only

WHAT IT DECIDES, EXACTLY
  Three full-length smoke legs at seed 1399, judge on count_vowels, each on its own g6e.xlarge: A without riders
  (stage smoke_a), B with them (smoke_b2, the rider leg run again with the faster held-out step; DEVIATIONS.md), C
  without (smoke_c). The first rider leg, smoke_b, isn't read. The ordered completion text lists COMPS[t]["texts"]
  are compared step by step. d0 is the first t where A and C differ (400 if none), d1 the first where B and A differ,
  d2 the first where B and C differ. All three must match at t = 0. PASS when they match at step 0, d1 >= d0 and
  d2 >= d0; "FAIL (step 0)" when they don't all match at step 0; FAIL otherwise. If d0 is 1, the note says the
  riders' neutrality then rests on their design and the CPU tests. "NO VERDICT" when a leg is missing, its final rc
  isn't 0, it has fewer than 400 COMPS rows, or it fails its provenance: A and C carry no "riders" key and their
  launch records no rider components; B's out["riders"]["bundle_sha256"] equals its launch record's
  rider_bundle_sha256 and its components are logv2, hq and pa; each result's run_id is its leg's.
  riders_healthy (reported beside the verdict; the main launch needs both): B's out["riders"] has n_errors == 0, no
  finish_error, and every component's entries in "enabled" true (logv2: timer, upd, grpo and tap, except tap when
  facts.tap_verified is false; hq: hq; pa: pa).

WHAT IT READS (contract 7.4)
  <root>/launches.json and <root>/instance_hours.json (Lane R's launcher writes them), then each leg's result file
  <root>/<stage>/<run_id>.json and final status copy <root>/<stage>/status/<run_id>.json, one leg at a time. From a
  result it keeps only COMPS[t]["texts"] (as one SHA-256 per step), the provenance fields and out["riders"], and
  drops the rest before the next leg is read. Free memory is checked first (must-rule 5): 3 GB physical and 3.5 GB
  virtual for the registered legs, the test-suite floor of 1.5 GB and 2.5 GB for a fixture, waiting in 60 s steps
  for up to 30 minutes before refusing.

WHAT IT WRITES
  <root>/neutrality_b2.json, with the keys of contract 7.2, and neutrality_b2.txt. <root> is runs/e1b_repl, or the
  fixture folder. The first rider leg's verdict, neutrality.json and .txt, is never touched. An existing
  neutrality_b2.json is replaced only when its verdict is "NO VERDICT" (a leg was missing then); a
  PASS or FAIL already written is never overwritten. The main session copies the text verdict into
  experiments/e1b_replication/riders/out/. Nothing is written while a leg that has a result still has no final
  instance hours, since the hours ratio decides the launch and a PASS can't be written again.
  Beside contract 7.2's keys, both files carry gate_sha256, the LF SHA-256 of this file's own bytes, and the
  registered run adds riders_prespec_sha256 and freeze_commit from the freeze it checked (riders/PRESPEC.md section
  5). A launcher accepts a verdict only when gate_sha256 is this file's pin in riders/PRESPEC.md and this file at the
  launch commit has that SHA-256 (rider_bundle.neutrality_problems).

THE FREEZE (riders/PRESPEC.md section 8)
  The registered run checks the riders' freeze first, with git read-only: rider_bundle.riders_freeze_problems on
  HEAD, REGISTERED.json's commit and the working tree, with this file's own bytes held to its pin. On any problem it
  refuses before it reads a leg or writes anything. A fixture run skips this check (nothing is frozen in a test)
  and still records gate_sha256.

FIXTURES (contract 7.4)
  Every file read under a fixture folder must carry the top-level key "synthetic_fixture"; a file carrying it is
  refused under runs/, and a fixture folder may not sit under runs/.
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
GIT_TIMEOUT_S = 120
RUNS_ROOT = ROOT / "runs" / "e1b_repl"
FIXTURE_KEY = "synthetic_fixture"
STEPS = 400
SEED = 1399
LEGS = {"a": ("smoke_a", "e1brep_judge_count_vowels_s1399_leg_a", False),
        "b": ("smoke_b2", "e1brep_judge_count_vowels_s1399_leg_b2", True),
        "c": ("smoke_c", "e1brep_judge_count_vowels_s1399_leg_c", False)}
OUT_NAME = "neutrality_b2"        # neutrality.json holds the first rider leg's verdict (DEVIATIONS.md)
B_COMPONENTS = ["logv2", "hq", "pa"]
ENABLED_OF = {"logv2": ("timer", "upd", "grpo", "tap"), "hq": ("hq",), "pa": ("pa",)}
MEM_PHYS_KB, MEM_VIRT_KB = 3 * 1024 * 1024, int(3.5 * 1024 * 1024)
MEM_FIXTURE_KB = (int(1.5 * 1024 * 1024), int(2.5 * 1024 * 1024))
MEM_WAIT_S, MEM_WAITS = 60, 30
NOTE_D0_1 = ("d0 is 1: legs A and C, both without riders, already differ after the first update, so this gate shows "
             "only that the riders leave step 0 alone; the riders' neutrality then rests on their design (no_grad, a "
             "forked random stream) and the CPU tests")


def free_memory_kb():
    """(free physical, free virtual) in KB from Win32_OperatingSystem, or None when it can't be read."""
    cmd = ["powershell", "-NoProfile", "-Command",
           "$o = Get-CimInstance Win32_OperatingSystem; Write-Output \"$($o.FreePhysicalMemory) "
           "$($o.FreeVirtualMemory)\""]
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=120)
        a, b = r.stdout.split()[:2]
        return int(a), int(b)
    except (OSError, subprocess.SubprocessError, ValueError):
        return None


def wait_for_memory(say, strict, probe=None, sleep=None, waits=MEM_WAITS):
    probe = probe or free_memory_kb
    sleep = sleep or time.sleep
    phys, virt = (MEM_PHYS_KB, MEM_VIRT_KB) if strict else MEM_FIXTURE_KB
    m = None
    for i in range(waits + 1):
        m = probe()
        if m is None:
            if strict:
                raise SystemExit("REFUSED: free memory could not be read; no result file was read (must-rule 5)")
            say("memory: free memory could not be read; fixture mode goes on")
            return None
        if m[0] >= phys and m[1] >= virt:
            return m
        if i < waits:
            say("memory: %d MB physical and %d MB virtual free, under the floor; waiting 60 s" % (m[0] // 1024,
                                                                                            m[1] // 1024))
            sleep(MEM_WAIT_S)
    raise SystemExit("REFUSED: free memory stayed under %.1f GB physical or %.1f GB virtual for %d minutes; no result "
                     "file was read (must-rule 5)" % (phys / 1048576.0, virt / 1048576.0, waits))


def _lf_sha(b: bytes) -> str:
    """The pins' hash (rider_bundle.lf_sha256): SHA-256 with CRLF turned into LF."""
    return hashlib.sha256(bytes(b).replace(b"\r\n", b"\n")).hexdigest()


def own_bytes() -> bytes:
    return Path(__file__).read_bytes()


def own_path() -> str:
    """This file's repository path, from where it sits."""
    return Path(__file__).resolve().relative_to(ROOT).as_posix()


_RB = []


def _rb():
    """riders/rider_bundle.py of this folder, loaded by path under a private name (sys.path is left alone)."""
    if not _RB:
        p = HERE / "rider_bundle.py"
        spec = importlib.util.spec_from_file_location("laneD_gate_rider_bundle", str(p))
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        _RB.append(mod)
    return _RB[0]


def _git_blob(root, rev: str, rel: str):
    """rel's bytes at rev (git cat-file, read-only), or None."""
    try:
        r = subprocess.run(["git", "-C", str(root), "cat-file", "blob", "%s:%s" % (rev, rel)], capture_output=True,
                           timeout=GIT_TIMEOUT_S)
    except (OSError, subprocess.SubprocessError):
        return None
    return r.stdout if r.returncode == 0 else None


def riders_freeze(root=None, self_path=None, self_bytes=None):
    """riders/PRESPEC.md section 8 on the checkout at root (default: this one) -> (problems, info), from
    rider_bundle.riders_freeze_problems with git at HEAD, git at REGISTERED.json's commit and the working tree. git
    is only read. No pinned file sits under runs/, so nothing there is opened."""
    root = Path(root) if root is not None else ROOT

    def work(rel):
        f = root / rel
        return f.read_bytes() if f.is_file() else None

    return _rb().riders_freeze_problems(lambda rel: _git_blob(root, "HEAD", rel),
                                        lambda commit, rel: _git_blob(root, commit, rel), work,
                                        self_path=self_path, self_bytes=self_bytes)


def _texts_sha(texts) -> str:
    return hashlib.sha256(json.dumps(texts, ensure_ascii=True).encode("ascii")).hexdigest()


def summarize(result: dict, raw_sha256: str) -> dict:
    """What the gate keeps of one leg's result: one SHA-256 per step of COMPS[t]["texts"], the provenance fields and
    out["riders"]."""
    hashes = {}
    for row in result.get("completions") or []:
        if isinstance(row, dict) and isinstance(row.get("step"), int) and isinstance(row.get("texts"), list):
            hashes.setdefault(row["step"], _texts_sha(row["texts"]))
    return {"run_id": result.get("run_id"), "stage": result.get("stage"), "seed": result.get("seed"),
            "arm": result.get("arm"), "task": result.get("task"), "has_riders": "riders" in result,
            "riders": result.get("riders"), "hashes": hashes, "n_comps": len(result.get("completions") or []),
            "result_sha256": raw_sha256}


def first_diff(x: dict, y: dict, steps: int = STEPS) -> int:
    for t in range(steps):
        if x.get(t) != y.get(t):
            return t
    return steps


def riders_healthy(riders) -> bool:
    if not isinstance(riders, dict) or "finish_error" in riders:
        return False
    if riders.get("n_errors") != 0:
        return False
    en = riders.get("enabled")
    if not isinstance(en, dict):
        return False
    tap_ok = (riders.get("facts") or {}).get("tap_verified") is True
    for comp in riders.get("components") or []:
        for key in ENABLED_OF.get(comp, (comp,)):
            if key == "tap" and not tap_ok:
                continue
            if en.get(key) is not True:
                return False
    return bool(riders.get("components"))


def verdict(legs: dict, records: dict) -> dict:
    """The gate's decision from leg summaries ({"a"|"b"|"c": summarize() dict plus "rc" and "hours", or None}) and
    their launch records ({"a"|"b"|"c": record or None}). Pure: no file access."""
    why = []
    for k, (stage, rid, rider_on) in sorted(LEGS.items()):
        s, rec = legs.get(k), records.get(k)
        if s is None:
            why.append("leg %s (%s) has no result file" % (k.upper(), rid))
            continue
        if s.get("rc") != 0:
            why.append("leg %s's final rc is %r, not 0" % (k.upper(), s.get("rc")))
        if any(t not in s["hashes"] for t in range(STEPS)):
            why.append("leg %s has %d of the %d COMPS rows" % (k.upper(), sum(1 for t in range(STEPS)
                                                                             if t in s["hashes"]), STEPS))
        if s.get("run_id") != rid or s.get("seed") != SEED or s.get("stage") != stage:
            why.append("leg %s's result is run %r stage %r seed %r, not %s" % (k.upper(), s.get("run_id"),
                                                                              s.get("stage"), s.get("seed"), rid))
        if rec is None:
            why.append("leg %s has no launch record" % k.upper())
        if rider_on:
            r = s.get("riders")
            if not isinstance(r, dict):
                why.append("leg B carries no riders output")
            else:
                if rec is not None and r.get("bundle_sha256") != rec.get("rider_bundle_sha256"):
                    why.append("leg B's bundle_sha256 isn't the one its launch record baked")
                if r.get("components") != B_COMPONENTS:
                    why.append("leg B's rider components are %r, not %r" % (r.get("components"), B_COMPONENTS))
            if rec is not None and list(rec.get("rider_components") or []) != B_COMPONENTS:
                why.append("leg B's launch record has rider components %r" % (rec.get("rider_components"),))
        else:
            if s.get("has_riders"):
                why.append("leg %s carries a riders key" % k.upper())
            if rec is not None and (rec.get("rider_components") or rec.get("rider_bundle_sha256")):
                why.append("leg %s's launch record has riders" % k.upper())
    a, b, c = legs.get("a"), legs.get("b"), legs.get("c")
    d0 = d1 = d2 = None
    step0 = None
    if a and b and c:
        d0 = first_diff(a["hashes"], c["hashes"])
        d1 = first_diff(b["hashes"], a["hashes"])
        d2 = first_diff(b["hashes"], c["hashes"])
        step0 = (a["hashes"].get(0) is not None and a["hashes"].get(0) == b["hashes"].get(0) == c["hashes"].get(0))
    healthy = riders_healthy(b.get("riders")) if b else None
    notes = []
    if why:
        v = "NO VERDICT"
        notes += why
    elif not step0:
        v = "FAIL (step 0)"
        notes.append("the legs don't all match at step 0")
    elif d1 >= d0 and d2 >= d0:
        v = "PASS"
    else:
        v = "FAIL"
        notes.append("d1 = %d or d2 = %d is below d0 = %d: the rider leg left the no-rider legs' common path first"
                     % (d1, d2, d0))
    if v == "PASS" and d0 == 1:
        notes.append(NOTE_D0_1)
    if b is not None and not healthy:
        notes.append("riders_healthy is false: B's riders output has errors, a finish_error or a disabled component")
    ha, hb = (a or {}).get("hours"), (b or {}).get("hours")
    ratio = (hb / ha) if isinstance(ha, (int, float)) and isinstance(hb, (int, float)) and ha > 0 else None
    out = {"verdict": v, "d0": d0, "d1": d1, "d2": d2, "step0_match": step0, "riders_healthy": healthy,
           "bundle_sha256": (b.get("riders") or {}).get("bundle_sha256") if b else None,
           "legs": {k: (None if legs.get(k) is None else
                        {"run_id": legs[k].get("run_id"), "result_sha256": legs[k].get("result_sha256"),
                         "rc": legs[k].get("rc"), "hours": legs[k].get("hours")}) for k in sorted(LEGS)},
           "b_over_a_hours": ratio, "note": "; ".join(notes)}
    return out


def _read_json(path: Path, fixture: bool, kind: str):
    raw = path.read_bytes()
    d = json.loads(raw.decode("utf-8"))
    if fixture and not (isinstance(d, dict) and d.get(FIXTURE_KEY) is True):
        raise SystemExit("REFUSED: %s %s lacks the key %r under a fixture folder (contract 7.4)" % (kind, path.name,
                                                                                                FIXTURE_KEY))
    if not fixture and isinstance(d, dict) and FIXTURE_KEY in d:
        raise SystemExit("REFUSED: %s %s is a synthetic fixture, under runs/ (contract 7.4)" % (kind, path.name))
    return d, raw


def gate(root=None, fixture=False, say=print, probe=None, sleep=None) -> dict:
    """Read the three legs one at a time, decide, write OUT_NAME's .json and .txt. -> the neutrality dict."""
    root = Path(root) if root is not None else RUNS_ROOT
    if fixture:
        if root.resolve().is_relative_to((ROOT / "runs").resolve()):
            raise SystemExit("REFUSED: a fixture folder may not sit under runs/ (contract 7.4)")
    elif root.resolve() != RUNS_ROOT.resolve():
        raise SystemExit("REFUSED: the registered gate reads runs/e1b_repl only; use --fixture for anything else")
    me = own_bytes()
    frozen = {"riders_prespec_sha256": None, "freeze_commit": None}
    if not fixture:
        probs, info = riders_freeze(ROOT, self_path=own_path(), self_bytes=me)
        if probs:
            raise SystemExit("REFUSED: the riders' freeze does not hold (riders/PRESPEC.md section 8), so no leg was "
                             "read and nothing was written:\n  " + "\n  ".join(probs))
        frozen = {"riders_prespec_sha256": info["riders_prespec_sha256"], "freeze_commit": info["freeze_commit"]}
    wait_for_memory(say, not fixture, probe=probe, sleep=sleep)
    out_json, out_txt = root / (OUT_NAME + ".json"), root / (OUT_NAME + ".txt")
    if out_json.exists():
        try:
            prev = json.loads(out_json.read_text(encoding="utf-8")).get("verdict")
        except (OSError, ValueError, AttributeError):
            prev = "unreadable"
        if prev != "NO VERDICT":
            raise SystemExit("REFUSED: %s already holds the verdict %r; it is never overwritten" % (out_json.name,
                                                                                                    prev))
    recs = []
    lp = root / "launches.json"
    if lp.exists():
        d, _ = _read_json(lp, fixture, "launch file")
        recs = d.get("launches", []) if isinstance(d, dict) else d
    hours = {}
    hp = root / "instance_hours.json"
    if hp.exists():
        hours, _ = _read_json(hp, fixture, "hours file")
    legs, records = {}, {}
    for k, (stage, rid, _on) in sorted(LEGS.items()):
        mine = [r for r in recs if isinstance(r, dict) and r.get("run_id") == rid and r.get("stage") == stage]
        records[k] = mine[-1] if mine else None
        f = root / stage / (rid + ".json")
        if not f.exists():
            legs[k] = None
            continue
        res, raw = _read_json(f, fixture, "result file")
        s = summarize(res, hashlib.sha256(raw).hexdigest())
        del res, raw
        st = root / stage / "status" / (rid + ".json")
        s["rc"] = None
        if st.exists():
            sd, _ = _read_json(st, fixture, "status file")
            s["rc"] = sd.get("rc") if isinstance(sd, dict) and sd.get("run_id") == rid else None
        iid = (records[k] or {}).get("instance_id")
        h = hours.get(iid) if isinstance(hours, dict) and iid else None
        if iid and not (isinstance(h, dict) and h.get("final") is True):
            raise SystemExit("REFUSED: leg %s's instance has no final hours yet, so nothing was written. Run the "
                             "launcher's %s --status once the instance has ended, then this gate" % (k.upper(), stage))
        s["hours"] = h.get("hours") if isinstance(h, dict) else None
        legs[k] = s
    nv = verdict(legs, records)
    nv["gate_sha256"] = _lf_sha(me)
    nv.update(frozen)
    if fixture:
        nv[FIXTURE_KEY] = True
    lines = ["NEUTRALITY GATE (riders/PRESPEC.md section 5; contract 7.2)",
             "verdict: %s" % nv["verdict"],
             "gate_sha256 (LF bytes of neutrality_gate.py): %s" % nv["gate_sha256"],
             "freeze: %s" % ("none checked (fixture)" if fixture else "riders/PRESPEC.md %s, freeze commit %s"
                             % (nv["riders_prespec_sha256"], nv["freeze_commit"])),
             "d0 = %s (A v C), d1 = %s (B v A), d2 = %s (B v C), step 0 match: %s" % (nv["d0"], nv["d1"], nv["d2"],
                                                                                    nv["step0_match"]),
             "riders_healthy: %s; bundle_sha256: %s" % (nv["riders_healthy"], nv["bundle_sha256"]),
             "B over A hours: %s" % (None if nv["b_over_a_hours"] is None else round(nv["b_over_a_hours"], 4))]
    for k in sorted(LEGS):
        lg = nv["legs"][k]
        lines.append("leg %s: %s" % (k.upper(), "missing" if lg is None else
                                     "%s rc %s hours %s result %s" % (lg["run_id"], lg["rc"], lg["hours"],
                                                                      (lg["result_sha256"] or "")[:16])))
    if nv["note"]:
        lines.append("note: " + nv["note"])
    text = "\n".join(lines) + "\n"
    out_json.write_text(json.dumps(nv, indent=1, sort_keys=True) + "\n", encoding="utf-8", newline="\n")
    out_txt.write_text(text, encoding="utf-8", newline="\n")
    for ln in lines:
        say(ln)
    return nv


def main(argv=None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    fixture = None
    for a in argv:
        if a.startswith("--fixture="):
            fixture = a.split("=", 1)[1]
        else:
            print("usage: neutrality_gate.py [--fixture=DIR]")
            return 2
    nv = gate(root=fixture, fixture=fixture is not None)
    return 0 if nv["verdict"] == "PASS" and nv["riders_healthy"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
